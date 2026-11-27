# Parity dump: decisions + Python Q, flat binary for tools/parity_d.cpp.
# Format: int32 N; per decision: int32 L; float meta70[70]; float typeflat[24];
# int32 hand[13]; uint8 hm[13]; int32 acts[32][5]; uint8 am[32][5];
# int32 res[32][12]; uint8 rm[32][12]; int32 tricks[16][13]; uint8 tm[16][13];
# float tags[16][11]; float qpy[32].
# Usage: ../.venv/bin/python dump_parity.py --ckpt $BIG2_MODELS_DIR/d_r60.pt --n 200 --out $BIG2_MODELS_DIR/d_parity.bin
import argparse
import struct

import numpy as np
import torch

import big2env
import dmc
from dmc import (flat_stats, load_typing, ns4, new_tstats, res_ids, tok_ids,
                 tok_tricks, trick_tags, type_weights, upd_tstats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import random
    random.seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_typing()
    model = dmc.ModelD().to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device))
    model.eval()
    recs = []
    guard_all = 0
    while len(recs) < a.n and guard_all < 4000:
        guard_all += 1
        hands = [sorted(h) for h in big2env.deal4()]
        turn = big2env.find_leader(hands)
        first = True
        table, played, tricks, curT = None, [], [], []
        cur = [[0] * 5 for _ in range(4)]
        ts = new_tstats()
        tmeta, tlead, tpass, new_trick = [], None, set(), True
        last, passes = turn, 0
        guard = 0
        while guard < 20000 and len(recs) < a.n:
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
                    with torch.no_grad():
                        q = model.qs(torch.from_numpy(meta).to(device),
                                     Hd.to(device), Hdm.to(device),
                                     [x[0].to(device) for x in toks],
                                     [x[1].to(device) for x in toks],
                                     [x[0].to(device) for x in res],
                                     [x[1].to(device) for x in res],
                                     Tt.to(device), Tm.to(device),
                                     torch.from_numpy(tags).to(device))
                    q = np.asarray(q, dtype=np.float32)
                    A = np.full((32, 5), 52, dtype=np.int32)
                    AM = np.ones((32, 5), dtype=np.uint8)
                    R = np.full((32, 12), 52, dtype=np.int32)
                    RM = np.ones((32, 12), dtype=np.uint8)
                    for i, ((aa, am), (rr, rm)) in enumerate(zip(toks, res)):
                        A[i] = aa.numpy().astype(np.int32)
                        AM[i] = am.numpy().astype(np.uint8)
                        R[i] = rr.numpy().astype(np.int32)
                        RM[i] = rm.numpy().astype(np.uint8)
                    qp = np.zeros(32, dtype=np.float32)
                    qp[:len(L)] = q
                    recs.append((len(L), s226[156:].astype(np.float32),
                                 tw.reshape(-1).astype(np.float32),
                                 Hd.numpy().astype(np.int32),
                                 Hdm.numpy().astype(np.uint8), A, AM, R, RM,
                                 Tt.numpy().astype(np.int32),
                                 Tm.numpy().astype(np.uint8),
                                 tags.astype(np.float32), qp))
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
    with open(a.out, "wb") as f:
        f.write(struct.pack("<i", len(recs)))
        for (Ln, m70, tw, hd, hm, A, AM, R, RM, Tc, Tm, tg, qp) in recs:
            f.write(struct.pack("<i", Ln))
            f.write(m70.tobytes())
            f.write(tw.tobytes())
            f.write(hd.tobytes())
            f.write(hm.tobytes())
            f.write(A.tobytes())
            f.write(AM.tobytes())
            f.write(R.tobytes())
            f.write(RM.tobytes())
            f.write(Tc.tobytes())
            f.write(Tm.tobytes())
            f.write(tg.tobytes())
            f.write(qp.tobytes())
    print("wrote", a.out, len(recs), "decisions")


if __name__ == "__main__":
    main()
