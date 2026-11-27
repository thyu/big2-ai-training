# Cross-play: model A seats vs model B seats, alternating sides per match.
# Usage: ../.venv-m3/bin/python xplay.py --a <a.pt> --b <b.pt> --matches 1000
# Reports match wins per side + behavior (passes/fives).
import argparse
import time

import numpy as np
import torch

import big2env
import dmc
from dmc import action_feats, flat_stats, hist_feats, ns4, tok_ids, tok_tricks


def play_x(modelA, modelB, a_seats, device, target=100):
    # a_seats: set of seats played by A; rest by B. Returns (winner, stats).
    hands = [sorted(h) for h in big2env.deal4()]
    tourney = [0, 0, 0, 0]
    prev = [[0] * 5 for _ in range(4)]
    prev_winner = None
    rnd = 0
    st = {"A": {"passes": 0, "fives": 0}, "B": {"passes": 0, "fives": 0}}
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
        last, passes = turn, 0
        guard, w_round, pts = 0, -1, 0
        while guard < 800:
            guard += 1
            hd = hands[turn]
            holds = any(c == 0 for c in hd)
            isA = turn in a_seats
            side = "A" if isA else "B"
            mv = None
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
                    s226 = np.array(big2env.encode_state2(hands, turn, table, played,
                                                          tourney, flat_stats(cur),
                                                          flat_stats(prev), 4),
                                    dtype=np.float32)
                    if isA:
                        acts = torch.from_numpy(np.stack([action_feats(c) for c in L])).to(device)
                        st_ = torch.from_numpy(s226).to(device)
                        h = torch.from_numpy(hist_feats(tricks, curT)).to(device)
                        q = modelA.qs(st_, acts, h).cpu().numpy()
                    else:
                        meta = torch.from_numpy(s226[156:]).to(device)
                        Hd, Hdm = tok_ids(hd, 13)
                        Hd, Hdm = Hd.to(device), Hdm.to(device)
                        toks = [tok_ids(c["cards"], 5) for c in L]
                        A_ = torch.stack([a for a, m in toks]).to(device)
                        AM_ = torch.stack([m for a, m in toks]).to(device)
                        toks = [tok_ids(c["cards"], 5) for c in L]
                        Tt, Tm = tok_tricks(tricks, curT)
                        Tt, Tm = Tt.to(device), Tm.to(device)
                        q = modelA_b_q(modelB, meta, Hd, Hdm, toks, Tt, Tm, device)
                    ai = int(np.argmax(q))
                    mv = L[ai]
            if mv is not None:
                if len(mv["cards"]) == 5:
                    st[side]["fives"] += 1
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
            st[side]["passes"] += 1
            passes += 1
            if passes >= 3:
                turn, table, passes = last, None, 0
                tricks.append(curT)
                curT = []
            else:
                turn = ns4(turn)
        if w_round < 0:
            break
        tourney[w_round] += pts
        prev = [r[:] for r in cur]
        prev_winner = w_round
    mw = max(range(4), key=lambda i: tourney[i])
    return mw, tourney, rnd, st


def modelA_b_q(modelB, meta, Hd, Hdm, toks, Tt, Tm, device):
    aL = [a.to(device) for a, m in toks]
    mL = [m.to(device) for a, m in toks]
    return modelB.qs(meta, Hd, Hdm, aL, mL, Tt, Tm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--matches", type=int, default=1000)
    ap.add_argument("--target", type=int, default=100)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mA, mB = dmc.QNet().to(device), dmc.ModelB().to(device)
    mA.load_state_dict(torch.load(a.a, map_location=device))
    mB.load_state_dict(torch.load(a.b, map_location=device))
    mA.eval()
    mB.eval()
    wA = wB = 0
    deals = 0
    stA = {"passes": 0, "fives": 0}
    stB = {"passes": 0, "fives": 0}
    t0 = time.time()
    for i in range(a.matches):
        a_seats = {0, 2} if i % 2 == 0 else {1, 3}
        with torch.no_grad():
            mw, tourney, rnds, st = play_x(mA, mB, a_seats, device, a.target)
        deals += rnds
        if mw in a_seats:
            wA += 1
        else:
            wB += 1
        for k in stA:
            stA[k] += st["A"][k]
            stB[k] += st["B"][k]
        if (i + 1) % 100 == 0:
            print(f"[{i + 1}/{a.matches}] A:{wA} B:{wB} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"CROSS A-vs-B over {a.matches}: A {wA} ({wA / a.matches:.2f}) "
          f"B {wB} ({wB / a.matches:.2f}) deals={deals}")
    print(f"per-match passes: A {stA['passes'] / a.matches:.1f} "
          f"B {stB['passes'] / a.matches:.1f}; fives: A {stA['fives'] / a.matches:.1f} "
          f"B {stB['fives'] / a.matches:.1f}")


if __name__ == "__main__":
    main()
