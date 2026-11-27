# Cross-play between two checkpoints of the SAME arch (a-vs-a or b-vs-b).
# Usage: ../.venv-m3/bin/python xplay_same.py --arch a --a <x.pt> --b <y.pt> --matches 200
import argparse
import time

import numpy as np
import torch

import big2env
import dmc
from dmc import action_feats, flat_stats, hist_feats, ns4, tok_ids, tok_tricks


def play_x(mX, mY, x_seats, device, arch, target=100):
    hands = [sorted(h) for h in big2env.deal4()]
    tourney = [0, 0, 0, 0]
    prev = [[0] * 5 for _ in range(4)]
    prev_winner = None
    rnd = 0
    st = {"X": {"passes": 0, "fives": 0}, "Y": {"passes": 0, "fives": 0}}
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
        while guard < 20000:
            guard += 1
            hd = hands[turn]
            holds = any(c == 0 for c in hd)
            model = mX if turn in x_seats else mY
            side = "X" if turn in x_seats else "Y"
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
                    if arch == "a":
                        acts = torch.from_numpy(np.stack([action_feats(c) for c in L])).to(device)
                        st_ = torch.from_numpy(s226).to(device)
                        h = torch.from_numpy(hist_feats(tricks, curT)).to(device)
                        q = model.qs(st_, acts, h).cpu().numpy()
                    else:
                        meta = torch.from_numpy(s226[156:]).to(device)
                        Hd, Hdm = tok_ids(hd, 13)
                        Hd, Hdm = Hd.to(device), Hdm.to(device)
                        toks = [tok_ids(c["cards"], 5) for c in L]
                        A_ = torch.stack([a for a, m in toks]).to(device)
                        AM_ = torch.stack([m for a, m in toks]).to(device)
                        Tt, Tm = tok_tricks(tricks, curT)
                        Tt, Tm = Tt.to(device), Tm.to(device)
                        aL = [a_.to(device) for a_ in A_]
                        mL = [m_.to(device) for m_ in AM_]
                        q = model.qs(meta, Hd, Hdm, aL, mL, Tt, Tm)
                        q = np.asarray(q)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["a", "b"], default="a")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--matches", type=int, default=200)
    ap.add_argument("--target", type=int, default=100)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cls = dmc.QNet if a.arch == "a" else dmc.ModelB
    mX, mY = cls().to(device), cls().to(device)
    mX.load_state_dict(torch.load(a.a, map_location=device))
    mY.load_state_dict(torch.load(a.b, map_location=device))
    mX.eval()
    mY.eval()
    wX = wY = 0
    deals = 0
    stX = {"passes": 0, "fives": 0}
    stY = {"passes": 0, "fives": 0}
    t0 = time.time()
    for i in range(a.matches):
        x_seats = {0, 2} if i % 2 == 0 else {1, 3}
        with torch.no_grad():
            mw, tourney, rnds, st = play_x(mX, mY, x_seats, device, a.arch, a.target)
        deals += rnds
        if mw in x_seats:
            wX += 1
        else:
            wY += 1
        for k in stX:
            stX[k] += st["X"][k]
            stY[k] += st["Y"][k]
        if (i + 1) % 50 == 0:
            print(f"[{i + 1}/{a.matches}] X:{wX} Y:{wY} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"CROSS X-vs-Y over {a.matches}: X {wX} ({wX / a.matches:.2f}) "
          f"Y {wY} ({wY / a.matches:.2f}) deals={deals}")
    print(f"per-match passes: X {stX['passes'] / a.matches:.1f} "
          f"Y {stY['passes'] / a.matches:.1f}; fives: X {stX['fives'] / a.matches:.1f} "
          f"Y {stY['fives'] / a.matches:.1f}")


if __name__ == "__main__":
    main()
