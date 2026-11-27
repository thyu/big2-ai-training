# Behavioral clustering collection: mixed-field matches, per-seat stats.
# Usage: ../.venv-m3/bin/python cluster_collect.py --matches 4000 --out /tmp/cluster_runs.jsonl
# Seats sampled per match from {rule0,rule1,rule2,policyA,policyB}.
# Row per seat per match: passes, plays, leads, five_leads, pairs, triples,
#   singles, twos_spent, cards_shed, won. Tourney fixed at zeros (isolate style).
import argparse
import json
import os
import random
import time

import numpy as np
import torch

import big2env
import dmc
from dmc import action_feats, hist_feats, ns4, tok_ids, tok_tricks

NS4 = {0: 2, 2: 1, 1: 3, 3: 0}


def play_one(agents, device, target=100, tourney=None):
    # agents: dict seat -> ("rule", lvl) | ("A", model) | ("B", model)
    # returns (winner, stats[4]) with stats dicts. tourney: starting scores;
    # randomize per deal to sample desperate/leading/trailing play.
    if tourney is None:
        tourney = [0, 0, 0, 0]
    hands = [sorted(h) for h in big2env.deal4()]
    turn = big2env.find_leader(hands)
    table = None
    played = []
    tricks, curT = [], []
    cur = [[0] * 5 for _ in range(4)]
    last, passes, first = turn, 0, True
    st = {i: {"passes": 0, "plays": 0, "leads": 0, "five_leads": 0,
              "pairs": 0, "triples": 0, "singles": 0, "twos": 0, "shed": 0}
          for i in range(4)}
    guard = 0
    while guard < 500:
        guard += 1
        hd = hands[turn]
        holds = any(c == 0 for c in hd)
        mv = None
        kind, payload = agents[turn]
        if first and holds:
            if table is None:
                mv = {"type": 0, "five_kind": 0, "cards": [0]}
            else:
                mv = big2env.ai_choose(hd, table, 0)
                has = mv is not None and 0 in mv["cards"]
                if mv is not None and not has:
                    s3 = {"type": 0, "five_kind": 0, "cards": [0]}
                    mv = s3 if big2env.beats(s3, table) else None
        elif kind == "rule":
            mv = big2env.ai_choose(hd, table, payload)
        else:
            L = big2env.legal_moves(hd, table)
            if not L:
                mv = None
            else:
                if kind == "A":
                    s = np.array(big2env.encode_state2(hands, turn, table, played,
                                                       tourney, [0] * 20, [0] * 20, 4),
                                 dtype=np.float32)
                    acts = torch.from_numpy(np.stack([action_feats(c) for c in L])).to(device)
                    h = torch.from_numpy(hist_feats(tricks, curT)).to(device)
                    with torch.no_grad():
                        q = payload.qs(torch.from_numpy(s).to(device), acts, h).cpu().numpy()
                    mv = L[int(np.argmax(q))]
                else:
                    meta = torch.from_numpy(
                        np.array(big2env.encode_state2(hands, turn, table, played,
                                                       tourney, [0] * 20, [0] * 20, 4),
                                 dtype=np.float32)[156:]).to(device)
                    toks = [tok_ids(c["cards"], 5) for c in L]
                    A = torch.stack([a for a, m in toks]).to(device)
                    AM = torch.stack([m for a, m in toks]).to(device)
                    Hd, Hdm = tok_ids(hd, 13)
                    Hd, Hdm = Hd.to(device), Hdm.to(device)
                    Tt, Tm = tok_tricks(tricks, curT)
                    Tt, Tm = Tt.to(device), Tm.to(device)
                    with torch.no_grad():
                        q = payload.qs(meta, Hd, Hdm,
                                       [a.to(device) for a, m in toks],
                                       [m.to(device) for a, m in toks],
                                       Tt, Tm).cpu().numpy()
                    mv = L[int(np.argmax(q))]
        lead = table is None
        if mv is not None:
            st[turn]["plays"] += 1
            st[turn]["shed"] += len(mv["cards"])
            if lead:
                st[turn]["leads"] += 1
            t = mv["type"]
            if t == 0:
                st[turn]["singles"] += 1
            elif t == 1:
                st[turn]["pairs"] += 1
            elif t == 2:
                st[turn]["triples"] += 1
            else:
                if len(mv["cards"]) == 5 and lead:
                    st[turn]["five_leads"] += 1
            if any((c // 4) == 12 for c in mv["cards"]):
                st[turn]["twos"] += 1
            for c in mv["cards"]:
                played.append(c)
                curT.append(c)
                hd.remove(c)
            table = mv
            last, passes, first = turn, 0, False
            if not hd:
                return turn, st
            turn = NS4[turn]
            continue
        if table is None:
            turn = NS4[turn]
            continue
        st[turn]["passes"] += 1
        passes += 1
        if passes >= 3:
            turn, table, passes = last, None, 0
            tricks.append(curT)
            curT = []
        else:
            turn = NS4[turn]
    return -1, st


_DEF_MODELS = os.environ.get("BIG2_MODELS_DIR") or os.path.join(os.path.expanduser("~"), "workspace", "big2-models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=4000)
    ap.add_argument("--out", default=os.path.join(_DEF_MODELS, "cluster_runs.jsonl"))
    ap.add_argument("--a-ckpt", default="")
    ap.add_argument("--b-ckpt", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mA, mB = dmc.QNet().to(device), dmc.ModelB().to(device)
    haveA, haveB = True, True
    try:
        mA.load_state_dict(torch.load(a.a_ckpt, map_location=device))
    except Exception as e:
        print("no A ckpt, rules-only pool:", e)
        haveA = False
    try:
        mB.load_state_dict(torch.load(a.b_ckpt, map_location=device))
    except Exception as e:
        print("no B ckpt, rules-only pool:", e)
        haveB = False
    mA.eval()
    mB.eval()
    pool = [("rule", 0), ("rule", 1), ("rule", 2)]
    if haveA:
        pool.append(("A", mA))
    if haveB:
        pool.append(("B", mB))
    t0 = time.time()
    with open(a.out, "w") as f:
        for i in range(a.matches):
            # random starting scores: one random leader near winning + spread.
            # samples trailing/leading/desperate play, not just 0-0 tactics.
            lead = random.choice(range(4))
            tourney = [random.randint(0, 60) for _ in range(4)]
            tourney[lead] = random.randint(70, 97)
            seats = {s: random.choice(pool) for s in range(4)}
            agents = {}
            for s, (k, p) in seats.items():
                agents[s] = ("rule", p) if k == "rule" else (k, p)
            w, st = play_one(agents, device, tourney=tourney)
            for s in range(4):
                k, p = seats[s]
                aname = f"{k}{p}" if k == "rule" else k
                f.write(json.dumps({"match": i, "seat": s, "agent": aname,
                                    "tourney": tourney,
                                    "won": 1 if w == s else 0, "st": st[s]}) + "\n")
            if (i + 1) % 200 == 0:
                print(f"[{i + 1}/{a.matches}] {(time.time() - t0):.0f}s", flush=True)
    print("wrote", a.out, f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
