# 4-way FFA cross-play: models A/B/C/D, one seat each, rotating seats.
# Usage: ../.venv/bin/python xplay4.py --a <a.pt> --b <b.pt> --c <c.pt> --d <d.pt> --matches 100
import argparse
import itertools
import time

import numpy as np
import torch

import big2env
import dmc
from dmc import (action_feats, flat_stats, hist_feats, load_typing, ns4,
                 new_tstats, tok_ids, tok_tricks, trick_tags, type_weights,
                 upd_tstats, _T_greedy, _T_inputs)

PERMS = list(itertools.permutations([0, 1, 2, 3]))  # seat -> model idx


PASS_CAND = False  # --pass-cand=1: transformer archs may pass greedily


def greedy(models, archs, mi, s226, turn, ts, hd, L, tricks, curT, tmeta,
           cur_meta, device, can_pass=False):
    if archs[mi] == "a":
        acts = torch.from_numpy(np.stack([action_feats(c) for c in L])).to(device)
        st_ = torch.from_numpy(s226).to(device)
        h = torch.from_numpy(hist_feats(tricks, curT)).to(device)
        return int(np.argmax(models[mi].qs(st_, acts, h).cpu().numpy()))
    cp = can_pass and archs[mi] in ("b", "c", "d")
    inp = _T_inputs(archs[mi], s226, turn, ts, hd, L, tricks, curT, tmeta, cur_meta, cp)
    return int(np.argmax(_T_greedy(archs[mi], models[mi], inp, device)))


def play_4(models, archs, perm, device, target=100):
    # perm: seat -> model idx. Returns (winning model idx, stats per model).
    hands = [sorted(h) for h in big2env.deal4()]
    tourney = [0, 0, 0, 0]
    prev = [[0] * 5 for _ in range(4)]
    prev_winner = None
    rnd = 0
    st = {m: {"passes": 0, "pairs": 0, "triples": 0, "fives": 0} for m in range(4)}
    while max(tourney) < target and rnd < 40:
        rnd += 1
        hands = [sorted(h) for h in big2env.deal4()]
        if prev_winner is None:
            turn = big2env.find_leader(hands)
            first = True
        else:
            turn = prev_winner
            first = False
        table, played, tricks, curT = None, [], [], []
        cur = [[0] * 5 for _ in range(4)]
        ts = new_tstats()
        tmeta, tlead, tpass, new_trick = [], None, set(), True
        last, passes = turn, 0
        guard, w_round, pts = 0, -1, 0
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
                    if archs[mi] == "a":
                        s226 = np.array(big2env.encode_state2(
                            hands, turn, table, played, tourney,
                            flat_stats(cur), flat_stats(prev), 4), dtype=np.float32)
                    else:
                        T = 16 if archs[mi] in ("c", "d") else 8
                        s226 = np.array(big2env.encode_state2(
                            hands, turn, table, played, tourney,
                            flat_stats(cur), flat_stats(prev), 4), dtype=np.float32)
                    ai = greedy(models, archs, mi, s226, turn, ts, hd, L,
                                  tricks, curT, tmeta, (tlead, tpass), device,
                                  table is not None and PASS_CAND)
                    mv = None if ai == len(L) else L[ai]
            if mv is not None:
                upd_tstats(ts, turn, mv, lead, False)
                n = len(mv["cards"])
                if n == 2:
                    st[mi]["pairs"] += 1
                elif n == 3:
                    st[mi]["triples"] += 1
                elif n == 5:
                    st[mi]["fives"] += 1
                if new_trick:
                    tlead, tpass, new_trick = turn, set(), False
                for c in mv["cards"]:
                    played.append(c)
                    curT.append(c)
                    hd.remove(c)
                table = mv
                last, passes, first = turn, 0, False
                if not hd:
                    left = [len(hands[i]) for i in range(4) if i != turn]
                    w_round = turn
                    pts = big2env.score_win(left)
                    break
                turn = ns4(turn)
                continue
            if table is None:
                turn = ns4(turn)
                continue
            upd_tstats(ts, turn, None, False, True)
            st[mi]["passes"] += 1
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
        if w_round < 0:
            break
        tourney[w_round] += pts
        prev_winner = w_round
    mw = max(range(4), key=lambda i: tourney[i])
    return perm[mw], tourney, rnd, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--c", required=True)
    ap.add_argument("--d", required=True)
    ap.add_argument("--matches", type=int, default=100)
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--pass-cand", type=int, default=0)
    a = ap.parse_args()
    global PASS_CAND
    PASS_CAND = bool(a.pass_cand)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_typing()
    cls = [dmc.QNet, dmc.ModelB, dmc.ModelC, dmc.ModelD]
    names = ["A", "B", "C", "D"]
    models = [c().to(device) for c in cls]
    for m, p in zip(models, [a.a, a.b, a.c, a.d]):
        m.load_state_dict(torch.load(p, map_location=device))
        m.eval()
    archs = ["a", "b", "c", "d"]
    wins = [0, 0, 0, 0]
    stT = {m: {"passes": 0, "pairs": 0, "triples": 0, "fives": 0} for m in range(4)}
    deals = 0
    t0 = time.time()
    for i in range(a.matches):
        perm = PERMS[i % len(PERMS)]
        with torch.no_grad():
            w, tourney, rnds, st = play_4(models, archs, perm, device, a.target)
        deals += rnds
        wins[w] += 1
        for m in range(4):
            stT[m]["passes"] += st[m]["passes"]
            stT[m]["pairs"] += st[m]["pairs"]
            stT[m]["triples"] += st[m]["triples"]
            stT[m]["fives"] += st[m]["fives"]
        if (i + 1) % 20 == 0:
            print(f"[{i + 1}/{a.matches}] " +
                  " ".join(f"{n}:{wins[m]}" for m, n in enumerate(names)) +
                  f" ({time.time() - t0:.0f}s)", flush=True)
    print(f"FFA over {a.matches}: " +
          " ".join(f"{n}={wins[m]} ({wins[m] / a.matches:.2f})" for m, n in enumerate(names)) +
          f" deals={deals}")
    for m, n in enumerate(names):
        print(f"  {n}: passes/match {stT[m]['passes'] / a.matches:.1f}, "
              f"pairs/match {stT[m]['pairs'] / a.matches:.1f}, "
              f"triples/match {stT[m]['triples'] / a.matches:.1f}, "
              f"fives/match {stT[m]['fives'] / a.matches:.1f}")


if __name__ == "__main__":
    main()
