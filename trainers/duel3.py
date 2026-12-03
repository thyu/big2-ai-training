# New-vs-baseline eval for the D-only era.
# 1 seat = new D (greedy) vs 3 seats = baseline D checkpoint in 3 styles:
# greedy / softmax-temp-0.7 / eps-greedy-0.05. Rotating seats, 100 matches.
# Reports wins + combo counts + passes + deal-wins by final combo size.
# Usage: ../.venv/bin/python duel3.py --new <pt> --base <pt> --matches 100 --target 100 --pass-cand 1
import argparse
import itertools
import time

import numpy as np
import torch

import big2env
import dmc
from dmc import (flat_stats, load_typing, ns4, new_tstats, tok_ids,
                 tok_tricks, trick_tags, type_weights, upd_tstats,
                 _T_greedy, _T_inputs)

PERMS = list(itertools.permutations([0, 1, 2, 3]))  # seat -> model idx

PASS_CAND = False
TEMP = 0.7
EPS = 0.05
STYLES = ["greedy", "greedy", "temp", "eps"]  # per model idx


def select(q, n_legal, style, can_pass):
    n = n_legal + (1 if can_pass else 0)
    q = np.asarray(q)[:n]
    if style == "temp":
        e = np.exp((q - q.max()) / TEMP)
        p = e / e.sum()
        return int(np.random.choice(len(p), p=p))
    if style == "eps" and np.random.random() < EPS:
        return int(np.random.randint(n))
    return int(np.argmax(q))


def play_4(models, perm, device, target=100):
    # All four models are arch "d". Returns (winning model idx, stats).
    hands = [sorted(h) for h in big2env.deal4()]
    tourney = [0, 0, 0, 0]
    prev = [[0] * 5 for _ in range(4)]
    prev_winner = None
    rnd = 0
    st = {m: {"passes": 0, "singles": 0, "pairs": 0, "triples": 0,
              "fives": 0, "pairbreaks": 0,
              "dealwin": {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}}
          for m in range(4)}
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
                    T = 16
                    s226 = np.array(big2env.encode_state2(
                        hands, turn, table, played, tourney,
                        flat_stats(cur), flat_stats(prev), 4), dtype=np.float32)
                    cur_meta = (tlead, tpass)
                    cp = PASS_CAND and (table is not None)
                    inp = _T_inputs("d", s226, turn, ts, hd, L, tricks, curT,
                                    tmeta, cur_meta, cp)
                    q = np.asarray(_T_greedy("d", models[mi], inp, device))
                    ai = select(q, len(L), STYLES[mi], cp)
                    mv = None if ai == len(L) else L[ai]
            if mv is not None:
                upd_tstats(ts, turn, mv, lead, False)
                n = len(mv["cards"])
                if n == 1:
                    st[mi]["singles"] += 1
                elif n == 2:
                    st[mi]["pairs"] += 1
                elif n == 3:
                    st[mi]["triples"] += 1
                elif n >= 5:
                    st[mi]["fives"] += 1
                if new_trick:
                    tlead, tpass, new_trick = turn, set(), False
                if len(mv["cards"]) == 1:
                    _r0 = mv["cards"][0] // 4
                    if sum(1 for c in hd if c // 4 == _r0) > 1:
                        st[mi]["pairbreaks"] += 1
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
                    st[mi]["dealwin"][min(n, 5)] += 1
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
        prev = [r[:] for r in cur]
        prev_winner = w_round
    mw = max(range(4), key=lambda i: tourney[i])
    return mw, tourney, rnd, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--matches", type=int, default=100)
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--pass-cand", type=int, default=1)
    a = ap.parse_args()
    global PASS_CAND
    PASS_CAND = bool(a.pass_cand)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load_typing()
    names = ["Dnew", "Dbase", "DbaseT", "DbaseE"]
    models = []
    for p in [a.new, a.base, a.base, a.base]:
        m = dmc.ModelD().to(device)
        m.load_state_dict(torch.load(p, map_location=device))
        m.eval()
        models.append(m)
    wins = [0, 0, 0, 0]
    stT = {m: {"passes": 0, "singles": 0, "pairs": 0, "triples": 0,
               "fives": 0, "pairbreaks": 0,
               "dealwin": {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}}
           for m in range(4)}
    deals = 0
    t0 = time.time()
    for i in range(a.matches):
        perm = PERMS[i % len(PERMS)]
        with torch.no_grad():
            w, tourney, rnds, st = play_4(models, perm, device, a.target)
        deals += rnds
        wins[w] += 1
        for m in range(4):
            for k in ("passes", "singles", "pairs", "triples", "fives", "pairbreaks"):
                stT[m][k] += st[m][k]
            for k in (1, 2, 3, 4, 5):
                stT[m]["dealwin"][k] += st[m]["dealwin"][k]
        if (i + 1) % 20 == 0:
            print(f"[{i + 1}/{a.matches}] " +
                  " ".join(f"{n}:{wins[m]}" for m, n in enumerate(names)) +
                  f" ({time.time() - t0:.0f}s)", flush=True)
    print(f"DUEL3 over {a.matches}: " +
          " ".join(f"{n}={wins[m]} ({wins[m] / a.matches:.2f})" for m, n in enumerate(names)) +
          f" deals={deals}")
    for m, n in enumerate(names):
        d = stT[m]
        dw = d["dealwin"]
        print(f"  {n}: wins={wins[m]} singles/match {d['singles'] / a.matches:.1f} "
              f"pairs/match {d['pairs'] / a.matches:.1f} "
              f"triples/match {d['triples'] / a.matches:.1f} "
              f"fives/match {d['fives'] / a.matches:.1f} "
              f"pairbreaks/match {d['pairbreaks'] / a.matches:.1f} "
              f"passes/match {d['passes'] / a.matches:.1f} "
              f"dealwin-by-final[1/2/3/4/5+]=" +
              "/".join(str(dw[k]) for k in (1, 2, 3, 4, 5)))


if __name__ == "__main__":
    main()
