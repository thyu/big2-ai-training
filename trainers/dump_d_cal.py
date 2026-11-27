# Calibration dump for D PTQ: real decision states from self-play.
# Saves padded full-legal-list inputs (L<=32) as .npz for quantize_d.py.
# Usage: ../.venv/bin/python dump_d_cal.py --ckpt $BIG2_MODELS_DIR/d_r60.pt --decisions 10000 --out $BIG2_MODELS_DIR/d_cal.npz
import argparse
import time

import numpy as np
import torch

import big2env
import dmc
from dmc import (flat_stats, load_typing, ns4, new_tstats, res_ids, tok_ids,
                 tok_tricks, trick_tags, type_weights, upd_tstats)

LMAX = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--decisions", type=int, default=10000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eps", type=float, default=0.15)
    a = ap.parse_args()
    import random
    random.seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_typing()
    model = dmc.ModelD().to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device))
    model.eval()
    bufs = {"meta": [], "hand": [], "hm": [], "acts": [], "am": [],
            "res": [], "rm": [], "tricks": [], "tm": [], "tags": []}
    n = 0
    m = 0
    while n < a.decisions:
        m += 1
        hands = [sorted(h) for h in big2env.deal4()]
        turn = big2env.find_leader(hands)
        first = True
        table, played, tricks, curT = None, [], [], []
        cur = [[0] * 5 for _ in range(4)]
        ts = new_tstats()
        tmeta, tlead, tpass, new_trick = [], None, set(), True
        last, passes = turn, 0
        guard = 0
        while guard < 20000 and n < a.decisions:
            guard += 1
            hd = hands[turn]
            holds = any(c == 0 for c in hd)
            mv, lead = None, table is None
            if first and holds:
                if table is None:
                    mv = {"type": 0, "five_kind": 0, "cards": [0]}
                else:
                    mv = big2env.ai_choose(hd, table, 0)
                    has = mv is not None and 0 in mv["cards"]
                    if mv is not None and not has:
                        s3 = {"type": 0, "five_kind": 0, "cards": [0]}
                        mv = s3 if big2env.beats(s3, table) else None
            else:
                L = big2env.legal_moves(hd, table)
                if not L:
                    mv = None
                else:
                    s226 = np.array(big2env.encode_state2(
                        hands, turn, table, played, [0, 0, 0, 0],
                        flat_stats(cur), flat_stats(cur), 4), dtype=np.float32)
                    tw = type_weights(ts, turn)
                    meta = np.concatenate([s226[156:], tw.reshape(-1)]).astype(np.float32)
                    Hd, Hdm = tok_ids(hd, 13)
                    toks = [tok_ids(c["cards"], 5) for c in L]
                    res = [res_ids(hd, c["cards"]) for c in L]
                    Tt, Tm = tok_tricks(tricks, curT, T=16)
                    tags = trick_tags(tmeta, (tlead, tpass), turn, 16)
                    # pad legal lists to LMAX
                    A = np.full((LMAX, 5), 52, dtype=np.int64)
                    AM = np.ones((LMAX, 5), dtype=bool)
                    R = np.full((LMAX, 12), 52, dtype=np.int64)
                    RM = np.ones((LMAX, 12), dtype=bool)
                    for i, ((aa, am), (rr, rm)) in enumerate(zip(toks, res)):
                        A[i] = aa.numpy()
                        AM[i] = am.numpy()
                        R[i] = rr.numpy()
                        RM[i] = rm.numpy()
                    bufs["meta"].append(meta)
                    bufs["hand"].append(Hd.numpy())
                    bufs["hm"].append(Hdm.numpy())
                    bufs["acts"].append(A)
                    bufs["am"].append(AM)
                    bufs["res"].append(R)
                    bufs["rm"].append(RM)
                    bufs["tricks"].append(Tt.numpy())
                    bufs["tm"].append(Tm.numpy())
                    bufs["tags"].append(tags)
                    n += 1
                    # play on (eps-greedy with live forward)
                    with torch.no_grad():
                        AH = torch.stack([x[0] for x in toks]).to(device)
                        AHm = torch.stack([x[1] for x in toks]).to(device)
                        RH = torch.stack([x[0] for x in res]).to(device)
                        RHm = torch.stack([x[1] for x in res]).to(device)
                        q = model.qs(torch.from_numpy(meta).to(device),
                                     Hd.to(device), Hdm.to(device),
                                     [x.to(device) for x in AH],
                                     [x.to(device) for x in AHm],
                                     [x.to(device) for x in RH],
                                     [x.to(device) for x in RHm],
                                     Tt.to(device), Tm.to(device),
                                     torch.from_numpy(tags).to(device))
                    q = np.asarray(q)
                    if random.random() < a.eps:
                        ai = random.randrange(len(L))
                        mv = L[ai]
                    else:
                        ai = int(np.argmax(q))
                        mv = L[ai]
            if mv is not None:
                upd_tstats(ts, turn, mv, lead, False)
                if new_trick:
                    tlead, tpass, new_trick = turn, set(), False
                for c in mv["cards"]:
                    played.append(c)
                    curT.append(c)
                    hd.remove(c)
                table = mv
                last, passes, first = turn, 0, False
                if not hd:
                    break
                turn = ns4(turn)
                continue
            if table is None:
                turn = ns4(turn)
                continue
            upd_tstats(ts, turn, None, False, True)
            tpass.add(turn)
            passes += 1
            if passes >= 3:
                turn, table, passes = last, None, 0
                tricks.append(curT)
                curT = []
                tmeta.append((tlead, set(tpass), last))
                new_trick = True
            else:
                turn = ns4(turn)
        if m % 200 == 0:
            print(f"[{n}/{a.decisions}] matches={m}", flush=True)
    out = {k: np.stack(v) for k, v in bufs.items()}
    np.savez_compressed(a.out, **out)
    print("wrote", a.out, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
