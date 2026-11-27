# PTQ for ModelD policy net: fp32 .pt + calibration .npz -> int8 C++ header.
# Quantized (per-output-channel int8): all Linears on the Q path
# (card qkv/out/ff, hist in_proj/out_proj/linear1/2, tag_proj, meta_tower, q_head).
# fp32: embeddings, biases, LayerNorms, rank tables, all softmax/pooling.
# Aux/V heads are deleted at export (training-only).
# Usage: ../.venv/bin/python quantize_d.py --pt $BIG2_MODELS_DIR/d_r60.pt
#          --cal $BIG2_MODELS_DIR/d_cal.npz --out ../src/weights_d_q.hpp [--ncal 2000]
import argparse

import numpy as np
import torch

import dmc
from dmc import load_typing



def cf(v):
    # C++ float literal that always parses: %.7g + forced fraction.
    v = float(v)
    s = f"{v:.7g}"
    if s in ("nan", "-nan", "inf", "-inf"):
        return "0.0f"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def qr(w):
    # per-output-channel int8
    m = w.abs().max(dim=1).values.clamp(min=1e-12)
    s = (m / 127.0)
    q = torch.clamp((w / s.unsqueeze(1)).round(), -127, 127).to(torch.int8)
    return q.numpy(), s.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ncal", type=int, default=2000)
    ap.add_argument("--prefix", default="D", help="weight namespace prefix")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    P = a.prefix
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_typing()
    model = dmc.ModelD().to(device)
    sd = torch.load(a.pt, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()

    # linears on the Q path: (param prefix, weight key, bias key)
    L = []
    for i in range(3):
        p = f"card_tr.{i}"
        L += [(f"C{i}QKV", f"{p}.qkv.weight", f"{p}.qkv.bias"),
              (f"C{i}OUT", f"{p}.out.weight", f"{p}.out.bias"),
              (f"C{i}FF0", f"{p}.ff.0.weight", f"{p}.ff.0.bias"),
              (f"C{i}FF1", f"{p}.ff.2.weight", f"{p}.ff.2.bias")]
    for i in range(2):
        p = f"hist_tr.layers.{i}"
        L += [(f"H{i}IN", f"{p}.self_attn.in_proj_weight", f"{p}.self_attn.in_proj_bias"),
              (f"H{i}OUT", f"{p}.self_attn.out_proj.weight", f"{p}.self_attn.out_proj.bias"),
              (f"H{i}L1", f"{p}.linear1.weight", f"{p}.linear1.bias"),
              (f"H{i}L2", f"{p}.linear2.weight", f"{p}.linear2.bias")]
    L += [("TAG", "tag_proj.weight", "tag_proj.bias"),
          ("META", "meta_tower.weight", "meta_tower.bias"),
          ("Q", "q_head.weight", "q_head.bias"),
          ("V", "v_head.weight", "v_head.bias")]

    # calibration: maxabs input per linear
    cal = np.load(a.cal)
    n = min(a.ncal, len(cal["meta"]))
    idx = np.random.RandomState(0).choice(len(cal["meta"]), n, replace=False)
    acts = {}

    actvals = {}

    def hook(name):
        def fn(mod, inp, out):
            v = inp[0].detach().float().abs().flatten()[::100]
            actvals.setdefault(name, []).append(v.cpu())
        return fn

    def hook_attn(tin, tout):
        # nested-tensor fastpath fuses out_proj: take its input from attn output
        def fn(mod, inp, out):
            if isinstance(out, tuple):
                out = out[0]
            vi = inp[0].detach().float().abs().flatten()[::100]
            vo = out.detach().float().abs().flatten()[::100]
            actvals.setdefault(tin, []).append(vi.cpu())
            actvals.setdefault(tout, []).append(vo.cpu())
        return fn

    mods = dict(model.named_modules())
    pname = {"C0QKV": "card_tr.0.qkv", "C0OUT": "card_tr.0.out",
             "C0FF0": "card_tr.0.ff.0", "C0FF1": "card_tr.0.ff.2",
             "C1QKV": "card_tr.1.qkv", "C1OUT": "card_tr.1.out",
             "C1FF0": "card_tr.1.ff.0", "C1FF1": "card_tr.1.ff.2",
             "C2QKV": "card_tr.2.qkv", "C2OUT": "card_tr.2.out",
             "C2FF0": "card_tr.2.ff.0", "C2FF1": "card_tr.2.ff.2",
             "H0L1": "hist_tr.layers.0.linear1", "H0L2": "hist_tr.layers.0.linear2",
             "H1L1": "hist_tr.layers.1.linear1", "H1L2": "hist_tr.layers.1.linear2",
             "TAG": "tag_proj", "META": "meta_tower", "Q": "q_head"}
    handles = []
    for tag, mp in pname.items():
        handles.append(mods[mp].register_forward_hook(hook(tag)))
    for i, (tin, tout) in enumerate([("H0IN", "H0OUT"), ("H1IN", "H1OUT")]):
        handles.append(mods[f"hist_tr.layers.{i}.self_attn"].register_forward_hook(
            hook_attn(tin, tout)))

    def T(x, dtype=None):
        t = torch.from_numpy(x).to(device)
        return t if dtype is None else t.to(dtype)

    with torch.no_grad():
        for s in range(0, n, a.batch):
            e = idx[s:s + a.batch]
            meta = T(cal["meta"][e])
            H = T(cal["hand"][e]).long()
            Hm = T(cal["hm"][e])
            A = T(cal["acts"][e]).long()
            AM = T(cal["am"][e])
            R = T(cal["res"][e]).long()
            RM = T(cal["rm"][e])
            Tc = T(cal["tricks"][e]).long()
            Tm = T(cal["tm"][e])
            Tg = T(cal["tags"][e])
            model(meta, H, Hm, A, AM, R, RM, Tc, Tm, Tg)
    for h in handles:
        h.remove()
    allt = dict(pname)
    allt.update({"H0IN": None, "H0OUT": None, "H1IN": None, "H1OUT": None})
    for tag in allt:
        assert tag in actvals and len(actvals[tag]) > 0, tag
        allv = torch.cat(actvals[tag])
        mx = allv.max().item()
        p999 = allv.float().quantile(0.999).item()
        import os as _e
        use_p999 = _e.environ.get("DQUANT_P999", "0") == "1"
        acts[tag] = max(p999 if use_p999 else mx, 1e-6)
        print(f"act {tag}: maxabs={mx:.4f} p999={p999:.4f} use_p999={use_p999} scale={acts[tag] / 127:.6f}")

    with open(a.out, "w") as f:
        f.write("// Auto-generated by tools/quantize_d.py (PTQ int8, ModelD Q path).\n")
        f.write("// Do not hand-edit. Aux/V heads deleted at export.\n")
        f.write("#pragma once\n#include <stdint.h>\n")
        FP32 = {"H0IN", "H0OUT", "H0L1", "H0L2", "H1IN", "H1OUT", "H1L1", "H1L2",
                "TAG", "META", "Q", "V"}
        for tag, wk, bk in L:
            w = sd[wk].float()
            b = sd[bk].float()
            if tag in FP32:
                arr = w.numpy()
                f.write(f"// {wk} {list(w.shape)} FP32 tail (exact)\n")
                f.write(f"inline constexpr float F_{P}_WF_{tag}[{arr.size}] = {{")
                f.write(",".join(cf(v) for v in arr.ravel()))
                f.write("};\n")
                f.write(f"inline constexpr float B_{P}_{tag}[{b.numel()}] = {{")
                f.write(",".join(f"{cf(v)}" for v in b.numpy().ravel()))
                f.write("};\n")
                continue
            q, sw = qr(w)
            f.write(f"// {wk} {list(w.shape)} act_in_maxabs={acts[tag]:.6g}\n")
            f.write(f"inline constexpr int8_t WQ_{P}_{tag}[{q.size}] = {{")
            f.write(",".join(str(int(v)) for v in q.ravel()))
            f.write("};\n")
            f.write(f"inline constexpr float WS_{P}_{tag}[{sw.size}] = {{")
            f.write(",".join(f"{cf(v)}" for v in sw.ravel()))
            f.write("};\n")
            f.write(f"inline constexpr float B_{P}_{tag}[{b.numel()}] = {{")
            f.write(",".join(f"{cf(v)}" for v in b.numpy().ravel()))
            f.write("};\n")
            f.write(f"inline constexpr float SA_{P}_{tag} = {cf(acts[tag] / 127)};\n")
        # fp32 tables: embeddings, norms, rank tables, type emb
        for key in ["rank_emb.weight", "suit_emb.weight", "type_emb.weight",
                    "card_tr.0.rank_table", "card_tr.1.rank_table", "card_tr.2.rank_table"]:
            arr = sd[key].float().numpy()
            nm = key.replace(".", "_").upper()
            f.write(f"inline constexpr float F_{P}_{nm}[{arr.size}] = {{")
            f.write(",".join(f"{cf(v)}" for v in arr.ravel()))
            f.write("};\n")
        for mod in [f"card_tr.{i}.n1" for i in range(3)] + [f"card_tr.{i}.n2" for i in range(3)] + \
                   [f"hist_tr.layers.{i}.norm1" for i in range(2)] + [f"hist_tr.layers.{i}.norm2" for i in range(2)]:
            for suf in ["weight", "bias"]:
                arr = sd[f"{mod}.{suf}"].float().numpy()
                nm = (mod + "_" + suf).replace(".", "_").upper()
                f.write(f"inline constexpr float F_{P}_{nm}[{arr.size}] = {{")
                f.write(",".join(f"{cf(v)}" for v in arr.ravel()))
                f.write("};\n")
        import json as _json, os as _os
        _mdir = _os.environ.get("BIG2_MODELS_DIR") or _os.path.normpath(_os.path.join(
            _os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", "..", "big2-models"))
        with open(_os.path.join(_mdir, "clusters.json")) as _cf:
            _cd = _json.load(_cf)
        for _nm, _arr in [("MEAN", _cd["scaler_mean"]), ("SCALE", _cd["scaler_scale"])]:
            f.write(f"inline constexpr float F_{P}_CENT_{_nm}[6] = {{")
            f.write(",".join(f"{cf(v)}" for v in _arr))
            f.write("};\n")
        _cc = np.array(_cd["centroids"])
        f.write(f"inline constexpr float F_{P}_CENT_CENTS[{_cc.size}] = {{")
        f.write(",".join(f"{cf(v)}" for v in _cc.ravel()))
        f.write("};\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
