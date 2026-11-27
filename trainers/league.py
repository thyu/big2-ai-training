# League trainer for archs b/c/d (dmc.py main() only knows a/b-matches).
# Deal + match modes, warm starts, cosine schedule, evals, checkpoints.
# Usage: ../.venv/bin/python league.py --model d --match 0 --games 1000 --out $BIG2_MODELS_DIR/d_prep.pt
import argparse
import random
import time as _t

import torch
import torch.nn as nn

import big2env
import dmc
from dmc import (ModelB, ModelC, ModelD, RunLogger, collect_T, collect_match_B,
                 collect_match_CD, farm, load_typing, lr_schedule, lr_update,
                 play_game_T, play_match_B, play_match_CD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["b", "c", "d"], required=True)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--eps", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warm-state", default="")
    ap.add_argument("--match", type=int, default=0)
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr-schedule", choices=["none", "cosine"], default="cosine")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--eval-deals", type=int, default=20)
    ap.add_argument("--eval-matches", type=int, default=3)
    ap.add_argument("--compile", type=int, default=0,
                    help="1 = torch.compile(model.forward) for faster collect/eval")
    ap.add_argument("--actors", type=int, default=2,
                    help="parallel collect workers (1 = serial, bit-identical)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "model:", a.model, "games:", a.games)
    torch.manual_seed(0)
    random.seed(0)
    cls = {"b": ModelB, "c": ModelC, "d": ModelD}[a.model]
    model = cls().to(device)
    if a.model in ("c", "d"):
        load_typing()
    import os as _os
    if a.warm_state and not _os.path.exists(a.warm_state):
        print("FATAL: warm-state missing:", a.warm_state)
        raise SystemExit(1)
    if a.warm_state:
        try:
            model.load_state_dict(torch.load(a.warm_state, map_location=device))
            print("warm-started from", a.warm_state)
        except Exception as e:
            print("FATAL: warm-state unreadable:", e)
            raise SystemExit(1)
    else:
        print("no warm start, from scratch")
    if a.compile:
        import torch._dynamo as _dyn
        _dyn.config.cache_size_limit = 64
        model.forward = torch.compile(model.forward, dynamic=True)
        print("torch.compile on (dynamic shapes)")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loss_fn = nn.MSELoss()
    ce_fn = nn.CrossEntropyLoss()

    log = RunLogger(a.out + ".jsonl")
    log.log(event="config", games=a.games, epochs=a.epochs, batch=a.batch,
            eps=a.eps, lr=a.lr, warm=(a.warm_state or "scratch"),
            model=a.model, git=RunLogger.gitrev(),
            params=sum(p.numel() for p in model.parameters()))
    total_games = 0
    mode = "match" if a.match else "deal"
    log.log(event="config", mode=mode, target=a.target if a.match else None)
    print("mode:", mode, ("target=%d" % a.target) if a.match else "")
    eps_now = a.eps
    sched_best, sched_stag, sched_extra = float("inf"), 0, 1.0
    for rnd in range(a.rounds):
        _t0 = _t.time()
        if a.lr_schedule == "cosine":
            lr_now = lr_schedule(a.lr, rnd, a.rounds, sched_best, sched_stag) * sched_extra
            lr_now = max(lr_now, 1e-6)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
        else:
            lr_now = a.lr
        stat = {"passes": 0, "singles": 0, "pairs": 0, "triples": 0, "fives": 0}
        if a.match:
            if a.model == "b":
                (MB, HB, HBm, AB, ABm, TB, TBm, G), mwins, deals = farm(
                    "b", model, "match_b", a.games, a.actors, rnd * 7919 + 13,
                    eps_now, (), a.target, stat)
                n = len(G)
                zR = torch.zeros(n, 12, dtype=torch.long)
                zRm = torch.zeros(n, 12, dtype=torch.bool)
                zTg = torch.zeros(n, 1)
                zCd = torch.zeros(n, 4)
                zMw = torch.zeros(n, dtype=torch.long)
                buf = (MB, HB, HBm, AB, ABm, zR, zRm, TB, TBm, zTg, G, zCd, zMw)
            else:
                (M, H, Hm, A, Am, R, Rm, T, Tm, Tg, G, Cd, Mw), mwins, deals = farm(
                    a.model, model, "match_cd", a.games, a.actors, rnd * 7919 + 13,
                    eps_now, (), a.target, stat)
                buf = (M, H, Hm, A, Am, R, Rm, T, Tm, Tg, G, Cd, Mw)
            total_games += deals
            log.log(event="collect", round=rnd, model=a.model, matches=a.games,
                    deals=deals, rows=len(G), mwins=mwins, behav=stat,
                    secs=round(_t.time() - _t0, 1))
            print(f"[r{rnd}] collected {len(G)} rows from {a.games} matches "
                  f"({deals} deals), wins={mwins}, {stat}")
        else:
            (M, H, Hm, A, Am, R, Rm, T, Tm, Tg, G, Cd, Mw), wins = farm(
                a.model, model, "deal_t", a.games, a.actors, rnd * 7919 + 13,
                eps_now)
            buf = (M, H, Hm, A, Am, R, Rm, T, Tm, Tg, G, Cd, Mw)
            total_games += a.games
            log.log(event="collect", round=rnd, model=a.model, games=a.games,
                    rows=len(G), wins=wins, secs=round(_t.time() - _t0, 1))
            print(f"[r{rnd}] collected {len(G)} rows, seat wins={wins}")
        M, H, Hm, A, Am, R, Rm, T, Tm, Tg, G, Cd, Mw = (x.to(device) for x in buf[:13])
        _t2 = _t.time()
        for ep in range(a.epochs):
            perm = torch.randperm(len(G))
            tot, nb = 0.0, 0
            for i in range(0, len(G), a.batch):
                b = perm[i:i + a.batch]
                opt.zero_grad()
                if a.model == "b":
                    q, v = model(M[b], H[b], Hm[b], A[b].unsqueeze(1),
                                 Am[b].unsqueeze(1), T[b], Tm[b])
                    q = q.squeeze(-1)
                    loss = loss_fn(q, G[b]) + 0.5 * loss_fn(v, G[b])
                elif a.model == "c":
                    q, v = model(M[b], H[b], Hm[b], A[b].unsqueeze(1),
                                 Am[b].unsqueeze(1), T[b], Tm[b])
                    q = q.squeeze(-1)
                    loss = loss_fn(q, G[b]) + 0.5 * loss_fn(v, G[b])
                else:
                    q, v, cards, mwin = model(M[b], H[b], Hm[b], A[b].unsqueeze(1),
                                              Am[b].unsqueeze(1), R[b].unsqueeze(1),
                                              Rm[b].unsqueeze(1), T[b], Tm[b], Tg[b])
                    q = q.squeeze(-1)
                    loss = loss_fn(q, G[b]) + 0.5 * loss_fn(v, G[b]) \
                        + 0.1 * loss_fn(cards, Cd[b])
                    if a.match:
                        loss = loss + 0.1 * ce_fn(mwin, Mw[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item()
                nb += 1
            print(f"[r{rnd}] ep{ep + 1} loss={tot / nb:.5f} (const={G.var().item():.5f})",
                  flush=True)
        log.log(event="train", round=rnd, epochs=a.epochs, rows=len(G),
                loss=round(tot / nb, 5), const=round(G.var().item(), 5),
                lr=lr_now, secs=round(_t.time() - _t2, 1))
        if a.lr_schedule == "cosine":
            mult, sched_best, sched_stag = lr_update(sched_best, sched_stag, tot / nb)
            sched_extra = max(1e-5 / max(a.lr, 1e-9), sched_extra * mult)
            print(f"[r{rnd}] lr={lr_now:.2e} (sched_extra={sched_extra:.2f})", flush=True)
        model.eval()
        w0, N = 0, a.eval_deals
        for _ in range(N):
            if a.model == "b":
                _, w, _ = play_game_T(model, "b", device, 0.0, rule_seats={1: 1, 2: 1, 3: 1})
            else:
                _, w, _ = play_game_T(model, a.model, device, 0.0,
                                      rule_seats={1: 1, 2: 1, 3: 1})
            if w == 0:
                w0 += 1
        print(f"[r{rnd}] eval deal-vs-rule1: {w0}/{N} = {w0 / N:.2f} (fair 0.25)")
        model.train()
        mw0, mwN, mdeals = 0, a.eval_matches, 0
        if a.match:
            for _ in range(mwN):
                if a.model == "b":
                    _, mw, _, rnds = play_match_B(model, device, 0.0,
                                                  rule_seats={1: 1, 2: 1, 3: 1},
                                                  target=a.target)
                else:
                    _, mw, _, rnds = play_match_CD(model, a.model, device, 0.0,
                                                   rule_seats={1: 1, 2: 1, 3: 1},
                                                   target=a.target)
                mdeals += rnds
                if mw == 0:
                    mw0 += 1
            print(f"[r{rnd}] eval match-vs-rule1: {mw0}/{mwN} (fair 0.25, {mdeals} deals)")
        import json
        ck = f"{a.out}.r{rnd}.pt"
        torch.save(model.state_dict(), ck)
        with open(ck + ".json", "w") as f:
            json.dump({"games": total_games, "round": rnd,
                       "eval_vs_rule1": w0 / N,
                       "eval_match_vs_rule1": mw0 / mwN if a.match else None,
                       "git": RunLogger.gitrev()}, f)
        log.log(event="eval", round=rnd, wins_vs_rule1=w0, n=N,
                match_wins_vs_rule1=mw0 if a.match else None,
                match_n=mwN if a.match else None, ckpt=ck)
        log.log(event="checkpoint", round=rnd, path=ck, games=total_games)
        eps_now = max(0.02, a.eps * (0.8 ** (rnd + 1)))
    torch.save(model.state_dict(), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
