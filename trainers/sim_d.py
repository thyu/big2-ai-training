# Full-model int8 simulation of ModelD in numpy (uses weights_d_q.hpp values).
# Decides: is remaining parity error quantization loss (sim~=C++) or C++ bug (sim~=fp32)?
# Usage: ../.venv/bin/python sim_d.py  (needs game-repo weights header + $BIG2_MODELS_DIR/d_cal.npz)
import re

import numpy as np
import os
import torch

import dmc
from dmc import load_typing, _models_home

W = {}
WS = {}
B = {}
SA = {}


def load_header(path="../src/weights_d_q.hpp"):
    txt = open(path).read()
    chunks = txt.split("};")

    def get(name):
        for ch in chunks:
            if name + "[" in ch:
                body = ch.split("{", 1)[1]
                vals = [v.strip() for v in body.split(",") if v.strip() != ""]
                return np.array([float(v.rstrip("f")) for v in vals], dtype=np.float32)
        raise KeyError(name)

    tags = ["C0QKV", "C0OUT", "C0FF0", "C0FF1", "C1QKV", "C1OUT", "C1FF0", "C1FF1",
            "C2QKV", "C2OUT", "C2FF0", "C2FF1", "H0IN", "H0OUT", "H0L1", "H0L2",
            "H1IN", "H1OUT", "H1L1", "H1L2", "TAG", "META", "Q"]
    for tag in tags:
        w = get("WQ_D_" + tag)
        o = int(re.search("WS_D_" + tag + r"\[(\d+)\]", txt).group(1))
        k = w.size // o
        W[tag] = w.reshape(o, k).astype(np.int64)
        WS[tag] = get("WS_D_" + tag)
        B[tag] = get("B_D_" + tag)
        SA[tag] = float(re.search("SA_D_" + tag + r" = (\S+?);", txt).group(1).rstrip("f"))


def lin(x, tag, relu=False):
    xq = np.clip(np.round(x / SA[tag]), -127, 127).astype(np.int64)
    y = (xq @ W[tag].T).astype(np.float32) * (WS[tag] * SA[tag]) + B[tag]
    return np.maximum(y, 0, dtype=np.float32) if relu else y


def layernorm(x, w, b, eps=1e-5):
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def softmax(x, mask=None):
    if mask is not None:
        x = np.where(mask, -1e30, x)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def main():
    load_header()
    load_typing()
    m = dmc.ModelD()
    sd = torch.load(os.path.join(_models_home(), "d_r60.pt"), map_location="cpu")
    m.load_state_dict(sd)
    m.eval()
    # fp32 reference tables
    rank_emb = sd["rank_emb.weight"].numpy()
    suit_emb = sd["suit_emb.weight"].numpy()
    type_emb = sd["type_emb.weight"].numpy()
    rank_tables = [sd[f"card_tr.{i}.rank_table"].numpy() for i in range(3)]
    n1 = [(sd[f"card_tr.{i}.n1.weight"].numpy(), sd[f"card_tr.{i}.n1.bias"].numpy(),
           sd[f"card_tr.{i}.n2.weight"].numpy(), sd[f"card_tr.{i}.n2.bias"].numpy()) for i in range(3)]
    hn = [(sd[f"hist_tr.layers.{i}.norm1.weight"].numpy(), sd[f"hist_tr.layers.{i}.norm1.bias"].numpy(),
           sd[f"hist_tr.layers.{i}.norm2.weight"].numpy(), sd[f"hist_tr.layers.{i}.norm2.bias"].numpy()) for i in range(2)]

    def tok(ids):
        ids = np.clip(ids, 0, 51)
        return np.concatenate([rank_emb[ids // 4], suit_emb[ids % 4]], axis=-1)

    def encode_cards(ids, mask):
        N = ids.shape[0]
        r = np.clip(ids // 4, 0, 13)
        x = tok(np.where(mask, 0, ids))
        for li in range(3):
            qkv = lin(x, f"C{li}QKV").reshape(N, 3, 8, 16)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            sc = (q[:, None, :, :] * k[:, :, None, :]).sum(-1) / 4.0 if False else np.einsum("nhd,mhd->hnm", q, k) / 4.0
            rd = np.abs(r[:, None] - r[None, :]).clip(0, 12)
            rd = np.where(mask[:, None] | mask[None, :], 0, rd)
            sc = sc + rank_tables[li][:, rd // 1].mean(axis=0) * 0  # placeholder, replaced below
            sc = np.einsum("nhd,mhd->hnm", q, k) / 4.0
            for h in range(8):
                sc[h] += rank_tables[li][h][rd]
            scm = np.broadcast_to(mask[None, None, :], sc.shape)
            allpad = scm.all(axis=-1, keepdims=True)
            sc = np.where(scm & ~allpad, -1e30, sc)
            a = np.exp(sc - sc.max(axis=-1, keepdims=True))
            a = a / a.sum(axis=-1, keepdims=True)
            o = np.einsum("hnm,mhd->nhd", a, v).reshape(N, 128)
            o = lin(o, f"C{li}OUT")
            x = layernorm(x + o, *n1[li][:2])
            x = layernorm(x + lin(x, f"C{li}FF0", True).pipe if False else lin(x, f"C{li}FF0", True), *n1[li][2:]) if False else x
            f1 = lin(x, f"C{li}FF0", True)
            x = layernorm(x + lin(f1, f"C{li}FF1"), *n1[li][2:])
            x = np.where(mask[:, None], 0.0, x)
        keep = (~mask).astype(np.float32)
        return (x * keep[:, None]).sum(0) / max(keep.sum(), 1.0)

    cal = np.load(os.path.join(_models_home(), "d_cal.npz"))
    n = min(200, len(cal["meta"]))
    agree_fp = 0
    agree_sim = 0
    maxe = 0.0
    with torch.no_grad():
        meta_t = torch.from_numpy(cal["meta"][:n]).float()
        H_t = torch.from_numpy(cal["hand"][:n]).long()
        Hm_t = torch.from_numpy(cal["hm"][:n])
        A_t = torch.from_numpy(cal["acts"][:n]).long()
        Am_t = torch.from_numpy(cal["am"][:n])
        R_t = torch.from_numpy(cal["res"][:n]).long()
        Rm_t = torch.from_numpy(cal["rm"][:n])
        T_t = torch.from_numpy(cal["tricks"][:n]).long()
        Tm_t = torch.from_numpy(cal["tm"][:n])
        Tg_t = torch.from_numpy(cal["tags"][:n]).float()
        q_fp, _, _, _ = m(meta_t, H_t, Hm_t, A_t, Am_t, R_t, Rm_t, T_t, Tm_t, Tg_t)
        q_fp = q_fp.numpy()
    for i in range(n):
        meta = cal["meta"][i]
        m70, tw = meta[:70], meta[70:].reshape(3, 8)
        te = (tw @ type_emb).reshape(-1)
        me = np.maximum(np.concatenate([m70, te]) @ np.zeros((94, 256)) + np.zeros(256), 0)  # placeholder
        me = np.maximum(lin(np.concatenate([m70, te]), "META", False), 0) if False else None
        me = np.maximum(lin(np.concatenate([m70, te])[None, :], "META")[0], 0)
        he = encode_cards(cal["hand"][i], cal["hm"][i])
        L = int((~cal["am"][i].all(axis=1)).sum())
        ae = np.stack([encode_cards(cal["acts"][i][j], cal["am"][i][j]) for j in range(L)])
        re_ = np.stack([encode_cards(cal["res"][i][j], cal["rm"][i][j]) for j in range(L)])
        te_ = np.stack([encode_cards(cal["tricks"][i][t], cal["tm"][i][t]) for t in range(16)])
        te2 = np.maximum(lin(np.concatenate([te_, cal["tags"][i]], axis=1), "TAG"), 0)
        hm = cal["tm"][i].all(axis=1)
        allpad = hm.all()
        hmm = hm & ~allpad
        tseq = te2.copy()
        for li in range(2):
            qkv = lin(tseq, f"H{li}IN").reshape(16, 3, 8, 16)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            sc = np.einsum("nhd,mhd->hnm", q, k) / 4.0
            sc = np.where(np.broadcast_to(hmm[None, None, :], sc.shape), -1e30, sc)
            a = np.exp(sc - sc.max(axis=-1, keepdims=True))
            a = a / a.sum(axis=-1, keepdims=True)
            o = np.einsum("hnm,mhd->nhd", a, v).reshape(16, 128)
            tseq = layernorm(tseq + lin(o, f"H{li}OUT"), *hn[li][:2])
            tseq = layernorm(tseq + lin(lin(tseq, f"H{li}L1", True), f"H{li}L2"), *hn[li][2:])
        hv = tseq[-1]
        heb = np.broadcast_to(he, (L, 128))
        meb = np.broadcast_to(me, (L, 256))
        hvb = np.broadcast_to(hv, (L, 128))
        qsim = lin(np.concatenate([heb, ae, re_, hvb, meb], axis=1), "Q").ravel()
        i_fp, i_sim = int(np.argmax(q_fp[i, :L])), int(np.argmax(qsim[:L]))
        i_c = -1  # filled by C++ run separately
        agree_sim += (i_fp == i_sim)
        maxe = max(maxe, float(np.abs(qsim[:L] - q_fp[i, :L]).max()))
    print(f"sim-vs-fp32: agree {agree_sim}/{n} maxabs {maxe:.5f}")


if __name__ == "__main__":
    main()
