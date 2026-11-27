# Duel gate: new champion vs incumbent, greedy 1v1 deals, alternating seats.
# Exit 0 (keep) iff new wins >= 40/100. False-revert ~2.5% at true parity.
# Usage: ../.venv-m3/bin/python deal_duel.py --arch d --new <pt> --old <pt> --deals 100
import argparse
import sys

import numpy as np
import torch

import big2env
import dmc
from dmc import (action_feats, flat_stats, hist_feats, load_typing, ns4,
                 new_tstats, tok_ids, tok_tricks, upd_tstats, _T_greedy, _T_inputs)


def play_duel(mN, mO, arch, new_seat, device):
    hands = [sorted(h) for h in big2env.deal4()[:2]]
    turn = 0 if any(c == 0 for c in hands[0]) else 1
    table, played, tricks, curT = None, [], [], []
    ts = new_tstats()
    tmeta, tlead, tpass, new_trick = [], None, set(), True
    last, passes = turn, 0
    guard, w = 0, -1
    while guard < 2000:
        guard += 1
        hd = hands[turn]
        holds = any(c == 0 for c in hd)
        mv, lead = None, table is None
        if holds and table is None:
            mv = {"type": 0, "five_kind": 0, "cards": [0]}
        else:
            L = big2env.legal_moves(hd, table)
            if L:
                model = mN if turn == new_seat else mO
                if arch == "a":
                    s226 = np.array(big2env.encode_state2(
                        [hd, [], [], []], 0, table, played, [0, 0, 0, 0],
                        flat_stats([[0] * 5 for _ in range(4)]),
                        flat_stats([[0] * 5 for _ in range(4)]), 4), dtype=np.float32)
                    acts = torch.from_numpy(np.stack([action_feats(c) for c in L])).to(device)
                    h = torch.from_numpy(hist_feats(tricks, curT)).to(device)
                    q = model.qs(torch.from_numpy(s226).to(device), acts, h).cpu().numpy()
                    mv = L[int(np.argmax(q))]
                else:
                    s226 = np.array(big2env.encode_state2(
                        [hd, [], [], []], 0, table, played, [0, 0, 0, 0],
                        flat_stats([[0] * 5 for _ in range(4)]),
                        flat_stats([[0] * 5 for _ in range(4)]), 4), dtype=np.float32)
                    inp = _T_inputs(arch, s226, turn, ts, hd, L, tricks, curT,
                                     tmeta, (tlead, tpass), table is not None)
                    q = np.asarray(_T_greedy(arch, model, inp, device))
                    ai = int(np.argmax(q))
                    mv = None if (table is not None and ai == len(L)) else L[ai]
        if mv is not None:
            upd_tstats(ts, turn, mv, lead, False)
            if new_trick:
                tlead, tpass, new_trick = turn, set(), False
            for c in mv["cards"]:
                played.append(c)
                curT.append(c)
                hd.remove(c)
            table = mv
            last, passes = turn, 0
            if not hd:
                w = turn
                break
            turn = 1 - turn
            continue
        if table is None:
            turn = 1 - turn
            continue
        upd_tstats(ts, turn, None, False, True)
        tpass.add(turn)
        passes += 1
        if passes >= 1:
            turn, table, passes = last, None, 0
            tricks.append(curT)
            curT = []
            tmeta.append((tlead, set(tpass), last))
            new_trick = True
        else:
            turn = 1 - turn
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["a", "b", "c", "d"], required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--deals", type=int, default=100)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_typing()
    cls = {"a": dmc.QNet, "b": dmc.ModelB, "c": dmc.ModelC, "d": dmc.ModelD}[a.arch]
    mN, mO = cls().to(device), cls().to(device)
    mN.load_state_dict(torch.load(a.new, map_location=device))
    mO.load_state_dict(torch.load(a.old, map_location=device))
    mN.eval()
    mO.eval()
    wins = [0, 0]
    for i in range(a.deals):
        with torch.no_grad():
            w = play_duel(mN, mO, a.arch, i % 2, device)
        if w < 0:
            continue
        wins[0 if w == i % 2 else 1] += 1
    keep = (wins[0] + wins[1]) > 0 and wins[0] / (wins[0] + wins[1]) >= 0.40
    print(f"DUEL new-vs-old over {a.deals}: new {wins[0]} old {wins[1]} " +
          ("KEEP" if keep else "REVERT"))
    return 0 if keep else 1


if __name__ == "__main__":
    sys.exit(main())
