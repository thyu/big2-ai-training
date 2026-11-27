# League deal-eval: 4-way single deals, rotating seats, greedy.
# Replaces rule-AI deal-eval as the tactics metric (rules stay a smoke test).
# Usage: ../.venv-m3/bin/python deal_eval.py --a <a.pt> --b .. --c .. --d .. --deals 200
import argparse
import itertools
import time

import numpy as np
import torch

import big2env
import dmc
from dmc import (action_feats, flat_stats, hist_feats, load_typing, ns4,
                 new_tstats, tok_ids, tok_tricks, upd_tstats)
from xplay4 import PERMS, greedy

NAMES = ["A", "B", "C", "D"]


def play_deal(models, archs, perm, device):
    hands = [sorted(h) for h in big2env.deal4()]
    turn = big2env.find_leader(hands)
    first = True
    table, played, tricks, curT = None, [], [], []
    ts = new_tstats()
    tmeta, tlead, tpass, new_trick = [], None, set(), True
    last, passes = turn, 0
    guard, w = 0, -1
    while guard < 20000:
        guard += 1
        hd = hands[turn]
        holds = any(c == 0 for c in hd)
        mi = perm[turn]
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
                    flat_stats([[0] * 5 for _ in range(4)]),
                    flat_stats([[0] * 5 for _ in range(4)]), 4), dtype=np.float32)
                import xplay4 as _x4
                ai = greedy(models, archs, mi, s226, turn, ts, hd, L,
                              tricks, curT, tmeta, (tlead, tpass), device,
                              table is not None and _x4.PASS_CAND)
                mv = None if ai == len(L) else L[ai]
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
                w = turn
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
    return perm[w] if w >= 0 else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--c", required=True)
    ap.add_argument("--d", required=True)
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--pass-cand", type=int, default=0)
    a = ap.parse_args()
    import xplay4 as _x4
    _x4.PASS_CAND = bool(a.pass_cand)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_typing()
    cls = [dmc.QNet, dmc.ModelB, dmc.ModelC, dmc.ModelD]
    models = [c().to(device) for c in cls]
    for m, p in zip(models, [a.a, a.b, a.c, a.d]):
        m.load_state_dict(torch.load(p, map_location=device))
        m.eval()
    archs = ["a", "b", "c", "d"]
    wins = [0, 0, 0, 0]
    t0 = time.time()
    for i in range(a.deals):
        perm = PERMS[i % len(PERMS)]
        with torch.no_grad():
            w = play_deal(models, archs, perm, device)
        if w >= 0:
            wins[w] += 1
        if (i + 1) % 50 == 0:
            print(f"[{i + 1}/{a.deals}] " +
                  " ".join(f"{n}:{wins[m]}" for m, n in enumerate(NAMES)) +
                  f" ({time.time() - t0:.0f}s)", flush=True)
    print(f"LEAGUE-DEALS over {a.deals}: " +
          " ".join(f"{n}={wins[m]} ({wins[m] / a.deals:.2f})" for m, n in enumerate(NAMES)))


if __name__ == "__main__":
    main()
