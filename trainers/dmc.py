# M3 DMC trainer (DouZero-style Deep Monte-Carlo) for Big2.
# Single-process smoke: collect K games -> train -> eval. Scale to
# multiprocess actors next. Uses python/big2env (C++ engine).
#   .venv/bin/python python/dmc.py --games 200 --epochs 5
import argparse
import math as _math
import random
import time as _t
import numpy as np
import torch
import torch.nn as nn

import big2env
import json
import os
import subprocess


def _models_home():
    """Durable checkpoint home (outside the repo). Override with BIG2_MODELS_DIR."""
    return os.environ.get("BIG2_MODELS_DIR") or os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "big2-models"))


_DEF_MODELS = _models_home()


class RunLogger:
    # JSONL: one dict per line. Events: config/collect/epoch/eval/checkpoint.
    def __init__(self, path):
        self.f = open(path, "a")

    def log(self, **kw):
        kw["t"] = _t.strftime("%Y-%m-%dT%H:%M:%S")
        self.f.write(json.dumps(kw) + "\n")
        self.f.flush()

    @staticmethod
    def gitrev():
        try:
            return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                           stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return "nogit"

NS, NA = 182, 57

# Combo bonus: small per-move reward for multi-card plays (pair/triple/five).
# Singles dominate because the win term only credits the winner's shed count;
# this pays for the act of building combos instead. Kept << 1.0 (win term)
# so match-winning stays the primary objective. Sized by card count so it
# works on every encoding path (57-dim feats for A, PAD-padded token ids
# for B/C/D): 1=single, 2=pair, 3=triple, 4+=bomb/five.
COMBO_BONUS = {0: 0.0, 1: 0.0, 2: 0.02, 3: 0.05, 4: 0.05}

def _move_cards(act):
    "List of card ids in a move. Accepts 57-dim feats or PAD-padded tokens."
    import numpy as _np
    a = _np.asarray(act).ravel()
    if len(a) >= 57:
        return [int(i) for i in range(52) if a[i] > 0][:32]
    return [int(c) for c in a if int(c) != PAD][:32]

def _hand_cards(hand):
    """List of card ids in a hand. Accepts 226-dim state (first 52) or
    PAD-padded token ids."""
    import numpy as _np
    a = _np.asarray(hand).ravel()
    if len(a) > 52:
        return [int(i) for i in range(52) if a[i] > 0]
    return [int(c) for c in a if int(c) != PAD]

def combo_bonus(act):
    """Bonus for the move's combo size. Works on feats or token ids."""
    try:
        n = len(_move_cards(act))
    except (IndexError, TypeError, ValueError):
        return 0.0
    return COMBO_BONUS.get(min(n, 4), 0.0)

# Breakup penalty: playing a card out of a bigger holding destroys future
# combos (single out of a pair, pair out of a triple). Small and symmetric
# with the combo bonus; the duel/FFA gates decide if the net overcorrects.
BREAKUP_PEN = {(1, 1): 0.03, (1, 2): 0.045, (1, 3): 0.06, (2, 1): 0.03}
# Five-break matched to the win term on purpose (see below): destroying a
# potential straight/flush/full house/quads costs as much as losing the
# match. Gentle values (0.04-0.06) never moved fives/match, so the choice is
# binary now: either the net learns to stop breaking fives, or every round
# fails the gates and training stalls (safe: reverts keep old weights).
# If the league freezes for >5 straight rounds, dial this back to ~0.2.
BREAKUP_CAP = 1.0
FIVE_BREAK = 1.0  # flat: destroying any potential 5-card combo

def _rank_scale(rank):
    """1.0x for 3s up to 2.0x for 2s: breaking high cards stings more,
    since high pairs/triples are the combos that actually win."""
    return 1.0 + rank / 12.0

def breakup_penalty(hand, act):
    """Penalty for spending a card that breaks a bigger holding.
    hand: pre-move hand (state vector or token ids). act: the move."""
    try:
        h = _hand_cards(hand)
        m = _move_cards(act)
    except (IndexError, TypeError, ValueError):
        return 0.0
    if not m or not h:
        return 0.0
    n = len(m)
    total = 0.0
    if n == 1:
        r = m[0] // 4
        k = sum(1 for c in h if c // 4 == r) - 1  # same rank left behind
        if k > 0:
            base = 0.05 if k >= 3 else BREAKUP_PEN.get((1, k), 0.0)
            total += base * _rank_scale(r)
        total += _breaks_five(h, m)
    elif n == 2 and m[0] // 4 == m[1] // 4:
        r = m[0] // 4
        k = sum(1 for c in h if c // 4 == r) - 2
        if k >= 1:
            total += BREAKUP_PEN[(2, 1)] * _rank_scale(r)
        total += _breaks_five(h, m)
    return min(total, BREAKUP_CAP)

def _breaks_five(h, m):
    """0.04 if playing cards m destroys a potential 5-card combo
    (straight / flush / full house / quads) present in pre-move hand h."""
    import numpy as _np
    try:
        hand = _hand_cards(h)
        mov = _move_cards(m)
    except (IndexError, TypeError, ValueError):
        return 0.0
    if not mov or not hand:
        return 0.0
    ranks = [0] * 13
    suits = [0] * 4
    for c in hand:
        ranks[c // 4] += 1
        suits[c % 4] += 1
    played_ranks = {}
    for c in mov:
        played_ranks[c // 4] = played_ranks.get(c // 4, 0) + 1
    # quads involving a played card
    for r, _ in played_ranks.items():
        if ranks[r] >= 4:
            return FIVE_BREAK
    if len(mov) == 1:
        r, s = mov[0] // 4, mov[0] % 4
        # flush: 5+ of this suit in hand
        if suits[s] >= 5:
            return FIVE_BREAK
        # straight run containing r (incl. A,2,3,4,5 wheel)
        for lo in range(max(0, r - 4), min(r, 8) + 1):
            if all(ranks[lo + d] > 0 for d in range(5)):
                return FIVE_BREAK
        if r in (11, 12, 0, 1, 2) and all(ranks[x] > 0 for x in (11, 12, 0, 1, 2)):
            return FIVE_BREAK
        # full house: triple of r + another pair, or pair of r + another triple
        if ranks[r] >= 3 and any(v >= 2 for i, v in enumerate(ranks) if i != r):
            return FIVE_BREAK
        if ranks[r] >= 2 and any(v >= 3 for i, v in enumerate(ranks) if i != r):
            return FIVE_BREAK
    if len(mov) == 2 and mov[0] // 4 == mov[1] // 4:
        # pair played out of a full-house holding: trips remain, FH dies
        r = mov[0] // 4
        if any(v >= 3 for i, v in enumerate(ranks) if i != r):
            return FIVE_BREAK
    return 0.0


def action_feats(combo):
    a = np.zeros(NA, dtype=np.float32)
    for c in combo["cards"]:
        a[c] = 1.0
    n = len(combo["cards"])
    a[52] = n / 5.0
    a[53] = combo["type"] / 4.0
    a[54] = combo["five_kind"] / 4.0
    top = combo["cards"][-1]
    a[55] = (top // 4) / 12.0
    a[56] = (top % 4) / 3.0
    return a


class QNet(nn.Module):
    """M3c: shared rank+suit card embeddings (the stepping stone).
    E[card] = [R[rank]|S[suit]] (52x32), SHARED hand/table/played/action.
    hand/table/played/action/hist planes pooled via E (mean = set repr),
    meta dims pass through. Layout in = layout out (182/57/5x52) so the
    data pipeline (big2env, dump, hist_feats) is UNCHANGED -- only the
    net internals differ. ~92k params. From scratch."""

    HIST_LEN, HIST_DIM, HIST_H = 5, 32, 64
    EMB = 16

    def __init__(self):
        super().__init__()
        self.rank_emb = nn.Embedding(13, self.EMB)
        self.suit_emb = nn.Embedding(4, self.EMB)
        self.state_tower = nn.Linear(96 + 26 + 4 + 40, 512)
        self.action_tower = nn.Linear(32 + 5, 64)
        self.hist_lstm = nn.LSTM(32, self.HIST_H, batch_first=True)
        self.q_head = nn.Linear(512 + 64 + self.HIST_H, 1)
        self.v_head = nn.Linear(512 + self.HIST_H, 1)

    def card_table(self):
        # (52, 32): row c = [R[c//4] | S[c%4]]. Shared by every plane group.
        r = torch.arange(13, device=self.rank_emb.weight.device).repeat_interleave(4)
        s = torch.arange(4, device=self.suit_emb.weight.device).repeat(13)
        return torch.cat([self.rank_emb(r), self.suit_emb(s)], dim=-1)

    def pooled(self, E, planes):
        # (..., 52) multi-hot -> (..., 32) MEAN of shared card vectors.
        # E = card_table() computed ONCE per forward (not per group).
        n = planes.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return (planes @ E) / n

    def _hist_emb(self, h):
        # h: (..., HIST_LEN, HIST_DIM) -> (..., HIST_H) last-step hidden
        _, (hn, _) = self.hist_lstm(h)
        return hn.squeeze(-3) if hn.dim() > 2 else hn.squeeze(0)

    def forward(self, s, a, h):
        # s: (..., 182) [hand52|table52|played52|meta26]
        # a: (..., 57) [cards52|meta5]; h: (..., 5, 52) trick planes
        E = self.card_table()  # once per forward; shared by all groups
        eh = self.pooled(E, s[..., 0:52])
        et = self.pooled(E, s[..., 52:104])
        ep = self.pooled(E, s[..., 104:156])
        se = torch.relu(self.state_tower(torch.cat([eh, et, ep, s[..., 156:]], dim=-1)))
        ea = self.pooled(E, a[..., 0:52])
        ae = torch.relu(self.action_tower(torch.cat([ea, a[..., 52:]], dim=-1)))
        he = self._hist_emb(self.pooled(E, h))
        he_b = he.expand(ae.shape[:-1] + (he.shape[-1],))
        se_b = se.expand(ae.shape[:-1] + (se.shape[-1],))
        q = self.q_head(torch.cat([se_b, ae, he_b], dim=-1)).squeeze(-1)
        v = self.v_head(torch.cat([se, he], dim=-1)).squeeze(-1)
        return q, v

    def qs(self, st, acts, hist):
        # st: (NS,) acts: (L, NA) hist: (5, 52) -> (L,) q-values
        with torch.no_grad():
            s_b = st.unsqueeze(0).expand(acts.shape[0], -1)
            h_b = hist.unsqueeze(0).expand(acts.shape[0], -1, -1)
            q, _ = self.forward(s_b, acts, h_b)
        return q

    def load_state_tower(self, m1_path, device):
        # Surgery: copy shared columns (pooled 96 + old meta 26), fresh-random
        # init for the 44 new dims (tourney 4 + cur/prev stats 40).
        try:
            sd = torch.load(m1_path, map_location=device)
        except FileNotFoundError:
            print("no warm start, from scratch")
            return
        with torch.no_grad():
            new_w = self.state_tower.weight
            old_w = sd["state_tower.weight"]
            new_w[:, :122] = old_w[:, :122]
            self.state_tower.bias.copy_(sd["state_tower.bias"])
            for k in ["action_tower.weight", "action_tower.bias",
                      "hist_lstm.weight_ih_l0", "hist_lstm.weight_hh_l0",
                      "hist_lstm.bias_ih_l0", "hist_lstm.bias_hh_l0",
                      "q_head.weight", "q_head.bias",
                      "v_head.weight", "v_head.bias",
                      "rank_emb.weight", "suit_emb.weight"]:
                if k in sd:
                    self.state_dict()[k].copy_(sd[k])
        print("warm-started via surgery from", m1_path)

class ModelB(nn.Module):
    """M3d TRANSFORMER model (~180k params, ~2x Model A compute).
    Same I/O contract as QNet: scores each legal (s, acts, h) -> (L,) Qs.
    Inside: shared rank/suit embeddings (32+32=64/card); ONE shared 2-layer
    card-Transformer (d=64, 4 heads, ff=256) encodes hand AND action cards
    AND trick cards; temporal 2-layer Transformer over <=8 trick embeddings;
    meta MLP 70->128. No CNN/MLP-only path remains."""

    def __init__(self, d=64, heads=4, layers=2, card_ff=256, hist_ff=128,
                 ntricks=8, maxcards=13):
        super().__init__()
        self.d = d
        self.ntricks = ntricks
        self.maxcards = maxcards
        self.rank_emb = nn.Embedding(13, d // 2)
        self.suit_emb = nn.Embedding(4, d // 2)
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads,
                                         dim_feedforward=card_ff,
                                         batch_first=True, dropout=0.0)
        self.card_tr = nn.TransformerEncoder(enc, num_layers=layers)
        henc = nn.TransformerEncoderLayer(d_model=d, nhead=heads,
                                          dim_feedforward=hist_ff,
                                          batch_first=True, dropout=0.0)
        self.hist_tr = nn.TransformerEncoder(henc, num_layers=layers)
        self.meta_tower = nn.Linear(70, 128)
        self.q_head = nn.Linear(64 + 64 + 64 + 128, 1)
        self.v_head = nn.Linear(64 + 64 + 128, 1)

    def tok(self, idx):
        # idx (...,) card ids 0..51 -> (..., 64). PAD=52 -> zeros (masked out by caller).
        idx = idx.clamp(min=0)
        r = (idx // 4).clamp(max=12)
        s_ = (idx % 4).clamp(max=3)
        return torch.cat([self.rank_emb(r), self.suit_emb(s_)], dim=-1)

    def encode_cards(self, idx, mask):
        # idx (..., K) + bool mask (..., K, True=pad) -> (..., 64) mean-pooled.
        # Fully-masked input (e.g. empty history on move 1) would crash CUDA's
        # nested-tensor fastpath; return zeros directly (pooled output is 0
        # anyway since keep/denom excludes every position).
        if bool(mask.all()):
            return torch.zeros(*idx.shape[:-1], 64, device=idx.device,
                               dtype=self.rank_emb.weight.dtype)
        x = self.tok(idx)
        x = self.card_tr(x, src_key_padding_mask=mask)
        keep = (~mask).float().unsqueeze(-1).clamp(min=0.0)
        # NOTE: no keepdim here -- (...,E)/(...,1) must stay (...,E).
        denom = keep.sum(dim=-2).clamp(min=1.0)
        return (x * keep).sum(dim=-2) / denom

    def forward(self, meta, hand, hand_mask, acts, acts_mask, tricks, tricks_mask):
        # meta (...,70); hand (...,13); acts (...,L,5); tricks (...,T,13).
        # Batch is () or (B,) -- TransformerEncoder takes at most one batch dim.
        he = self.encode_cards(hand, hand_mask)                       # (...,64)
        me = torch.relu(self.meta_tower(meta))                        # (...,128)
        B = he.shape[:-1]
        L = acts.shape[-2]
        Af = acts.reshape(-1, acts.shape[-1])
        AMf = acts_mask.reshape(-1, acts_mask.shape[-1])
        ae = self.encode_cards(Af, AMf).view(*B, L, -1)               # (...,L,64)
        Tf = tricks.reshape(-1, tricks.shape[-1])
        TMf = tricks_mask.reshape(-1, tricks_mask.shape[-1])
        te = self.encode_cards(Tf, TMf).view(*B, self.ntricks, -1)    # (...,T,64)
        # A trick row fully PAD = no info; mask it. If ALL tricks are empty
        # (first move of a match), attend everything: one consistent state.
        hm = tricks_mask.all(dim=-1)                                  # (...,T) True=ignore
        allpad = hm.all(dim=-1, keepdim=True)                         # (...,1)
        hm = hm & ~allpad
        tseq = self.hist_tr(te, src_key_padding_mask=hm)              # (...,T,64)
        hv = tseq[..., -1, :]                                         # last trick -> 64
        he_b = he.unsqueeze(-2).expand(*B, L, -1)
        me_b = me.unsqueeze(-2).expand(*B, L, -1)
        hv_b = hv.unsqueeze(-2).expand(*B, L, -1)
        q = self.q_head(torch.cat([he_b, ae, hv_b, me_b], dim=-1)).squeeze(-1)
        v = self.v_head(torch.cat([he, hv, me], dim=-1)).squeeze(-1)
        return q, v

    def qs(self, meta, hand_ids, hand_mask, acts_ids, acts_masks,
             trick_ids, trick_mask):
        # All inputs on device. meta (70,), hand (13,), acts lists of (5,),
        # tricks (T,13). Returns (L,) q-values on CPU.
        with torch.no_grad():
            A = torch.stack(acts_ids).unsqueeze(0)      # (1,L,5)
            AM = torch.stack(acts_masks).unsqueeze(0)   # (1,L,5)
            H = hand_ids.unsqueeze(0)                   # (1,13)
            Hm = hand_mask.unsqueeze(0)
            Mm = meta.unsqueeze(0)                      # (1,70)
            Tt = trick_ids.unsqueeze(0)                 # (1,T,13)
            Tm = trick_mask.unsqueeze(0)
            q, _ = self.forward(Mm, H, Hm, A, AM, Tt, Tm)
            return q[0].cpu()


def ns4(s):
    return {0: 2, 2: 1, 1: 3, 3: 0}[s]


import math as _math


def lr_schedule(base, rnd, total, best, stagnant, warmup_rounds=2,
                min_factor=0.1, backoff=0.5, patience=2):
    """Cosine decay with linear warmup + plateau backoff.
    Call once per round with the round's train loss afterwards via
    lr_update(); returns the lr to use for this round."""
    if rnd < warmup_rounds:
        f = 0.1 + 0.9 * (rnd + 1) / max(1, warmup_rounds)
    else:
        prog = (rnd - warmup_rounds + 1) / max(1, total - warmup_rounds)
        prog = min(1.0, max(0.0, prog))
        f = min_factor + 0.5 * (1.0 - min_factor) * (1.0 + _math.cos(_math.pi * prog))
    return base * f


def lr_update(best, stagnant, round_loss, backoff=0.5, patience=2, floor=1e-5):
    """Plateau backoff: halve the extra multiplier after `patience`
    non-improving rounds. Returns (mult, best, stagnant)."""
    if round_loss < best - 1e-6:
        return 1.0, round_loss, 0
    stagnant += 1
    if stagnant >= patience:
        return backoff, best, 0
    return 1.0, best, stagnant


def hist_feats(tricks, cur):
    # Last 4 completed tricks + current partial -> 5x52 binary (oldest first).
    seq = tricks[-4:] + [cur]
    while len(seq) < 5:
        seq = [[]] + seq
    h = np.zeros((5, 52), dtype=np.float32)
    for i, t in enumerate(seq[-5:]):
        for c in t:
            h[i, c] = 1.0
    return h


PAD = 52


def tok_ids(cards, n):
    ids = list(cards[:n]) + [PAD] * max(0, n - len(cards))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(
        [c == PAD for c in ids], dtype=torch.bool)


def tok_tricks(tricks, cur, T=8, K=13):
    seq = (tricks + [cur])[-T:]
    while len(seq) < T:
        seq = [[]] + seq
    ids, m = [], []
    for t in seq:
        row = list(t[:K]) + [PAD] * max(0, K - len(t[:K]))
        ids.append(row)
        m.append([c == PAD for c in row])
    return torch.tensor(ids, dtype=torch.long), torch.tensor(m, dtype=torch.bool)


def play_game(model, device, eps, rule_seats=()):
    # rule_seats: {seat: level} for non-policy seats. Returns rows + winner/pts.
    hands = [sorted(h) for h in big2env.deal4()]
    turn = big2env.find_leader(hands)
    table = None
    played = []
    tricks, cur = [], []  # completed tricks + current trick (card idx lists)
    last, passes = turn, 0
    first = True
    rows = []  # (seat, s, acts, ai, hist)
    guard = 0
    while guard < 500:
        guard += 1
        hd = hands[turn]
        holds = any(c == 0 for c in hd)  # 3D = idx 0 (rank0 suit0)
        s = np.array(big2env.encode_state2(hands, turn, table, played,
                                           [0, 0, 0, 0], [0] * 20, [0] * 20, 4),
                     dtype=np.float32)
        h = hist_feats(tricks, cur)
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
        elif turn in rule_seats:
            mv = big2env.ai_choose(hd, table, rule_seats[turn])
        else:
            L = big2env.legal_moves(hd, table)
            if not L and table is not None:
                mv = None  # must pass
            elif not L:
                mv = None
            else:
                st = torch.from_numpy(s).to(device)
                acts = torch.from_numpy(np.stack([action_feats(c) for c in L])).to(device)
                hh = torch.from_numpy(h).to(device)
                q = model.qs(st, acts, hh).cpu().numpy()
                if random.random() < eps:
                    # uniform over plays (+ occasional deliberate pass)
                    if table is not None and random.random() < 0.1:
                        mv = None
                        ai = -1
                    else:
                        ai = random.randrange(len(L))
                        mv = L[ai]
                else:
                    ai = int(np.argmax(q))
                    mv = L[ai]
                if mv is not None:
                    rows.append((turn, s, [action_feats(c) for c in L], ai, h))
        if mv is not None:
            for c in mv["cards"]:
                played.append(c)
                cur.append(c)
                hd.remove(c)
            table = mv
            last, passes, first = turn, 0, False
            if not hd:
                left = [len(hands[i]) for i in range(4) if i != turn]
                return rows, turn, big2env.score_win(left)
            turn = ns4(turn)
            continue
        if table is None:
            turn = ns4(turn)
            continue
        passes += 1
        if passes >= 3:
            turn, table, passes = last, None, 0
            tricks.append(cur)
            cur = []
        else:
            turn = ns4(turn)
    return rows, -1, 0


def flat_stats(cur):
    return [v for seat in cur for v in seat]


def play_match(model, device, eps, rule_seats=(), target=100, stat=None):
    # Full match to `target` points. Returns labeled rows + match winner + totals.
    # Row: (seat, s182+, acts, ai, h, round_gain, round_mo)
    tourney = [0, 0, 0, 0]
    prev = [[0] * 5 for _ in range(4)]
    rounds = []  # (rows, winner, pts)
    prev_winner = None
    rnd = 0
    ndec = 0  # decisions this match; abort at cap (hang guard)
    while max(tourney) < target and rnd < 40:
        rnd += 1
        hands = [sorted(h) for h in big2env.deal4()]
        if prev_winner is None:
            turn = big2env.find_leader(hands)
            first = True
        else:
            turn = prev_winner  # winner leads next deal, no 3D force (mirrors engine)
            first = False
        table = None
        played = []
        tricks, curT = [], []
        cur = [[0] * 5 for _ in range(4)]
        last, passes = turn, 0
        rows = []
        guard = 0
        w_round, pts_round = -1, 0
        while guard < 800:
            guard += 1
            ndec += 1
            if ndec > 30000:
                return [], -2, tourney, rnd  # skipped: pathological match
            hd = hands[turn]
            holds = any(c == 0 for c in hd)
            s = np.array(big2env.encode_state2(hands, turn, table, played, tourney,
                                              flat_stats(cur), flat_stats(prev), 4),
                         dtype=np.float32)
            h = hist_feats(tricks, curT)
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
            elif turn in rule_seats:
                mv = big2env.ai_choose(hd, table, rule_seats[turn])
            else:
                L = big2env.legal_moves(hd, table)
                if not L:
                    mv = None  # must pass (or empty hand, impossible here)
                else:
                    st = torch.from_numpy(s).to(device)
                    acts = torch.from_numpy(np.stack([action_feats(c) for c in L])).to(device)
                    hh = torch.from_numpy(h).to(device)
                    q = model.qs(st, acts, hh).cpu().numpy()
                    if random.random() < eps:
                        if table is not None and random.random() < 0.1:
                            mv = None
                            ai = -1
                        else:
                            ai = random.randrange(len(L))
                            mv = L[ai]
                    else:
                        ai = int(np.argmax(q))
                        mv = L[ai]
                    if mv is not None:
                        rows.append((turn, s, [action_feats(c) for c in L], ai, h))
            if mv is not None:
                tmap = {0: 1, 1: 2, 2: 3, 3: 4, 4: 4}
                cur[turn][tmap[mv["type"]]] += 1
                if stat is not None:
                    stat[{0: "singles", 1: "pairs", 2: "triples"}.get(mv["type"], "fives")] += 1
                for c in mv["cards"]:
                    played.append(c)
                    curT.append(c)
                    hd.remove(c)
                table = mv
                last, passes, first = turn, 0, False
                if not hd:
                    left = [len(hands[i]) for i in range(4) if i != turn]
                    w_round = turn
                    pts_round = big2env.score_win(left)
                    break
                turn = ns4(turn)
                continue
            if table is None:
                turn = ns4(turn)
                continue
            if mv is None:
                cur[turn][0] += 1  # all passes counted here, every branch
                if stat is not None:
                    stat["passes"] += 1
            passes += 1
            if passes >= 3:
                turn, table, passes = last, None, 0
                tricks.append(curT)
                curT = []
            else:
                turn = ns4(turn)
        if w_round < 0:
            break
        rounds.append((rows, w_round, pts_round))
        tourney[w_round] += pts_round
        prev = [r[:] for r in cur]
        prev_winner = w_round
    if not rounds:
        return [], -1, tourney, 0
    mw = max(range(4), key=lambda i: tourney[i])
    buf_s, buf_a, buf_h, buf_g = [], [], [], []
    for rows, w, pts in rounds:
        for seat, st, acts, ai, h in rows:
            mterm = 1.0 if seat == mw else -1.0 / 3.0
            gain = pts if seat == w else 0.0
            mo = 0.0 if seat == w else pts / 3.0
            g = (mterm + 0.1 * (gain - mo) / 39.0 + combo_bonus(acts[ai])
                 - breakup_penalty(st, acts[ai]))
            buf_s.append(st)
            buf_a.append(acts[ai])
            buf_h.append(h)
            buf_g.append(g)
    return (np.stack(buf_s), np.stack(buf_a), np.stack(buf_h),
            np.array(buf_g, dtype=np.float32)), mw, tourney, rnd


def collect(model, device, n, eps, rule_seats=()):
    buf_s, buf_a, buf_h, buf_g = [], [], [], []
    wins = [0, 0, 0, 0]
    for _ in range(n):
        rows, w, pts = play_game(model, device, eps, rule_seats)
        if w < 0:
            continue
        wins[w] += 1
        for seat, s, acts, ai, h in rows:
            gain = pts if seat == w else 0.0
            mo = 0.0 if seat == w else pts / 3.0
            g = (gain - mo) / 39.0
            buf_s.append(s)
            buf_a.append(acts[ai])
            buf_h.append(h)
            buf_g.append(g)
    return (np.stack(buf_s), np.stack(buf_a), np.stack(buf_h),
            np.array(buf_g, dtype=np.float32)), wins


def play_match_B(model, device, eps, rule_seats=(), target=100, stat=None):
    # Same game as play_match, but rows carry TOKEN tensors for ModelB:
    # (seat, meta70, hand13, hand_mask, act5, act_mask, tricks8x13, tricks_mask, G later)
    tourney = [0, 0, 0, 0]
    prev = [[0] * 5 for _ in range(4)]
    rounds = []
    prev_winner = None
    rnd = 0
    ndec = 0  # decisions this match; abort at cap (hang guard)
    while max(tourney) < target and rnd < 40:
        rnd += 1
        hands = [sorted(h) for h in big2env.deal4()]
        if prev_winner is None:
            turn = big2env.find_leader(hands)
            first = True
        else:
            turn = prev_winner
            first = False
        table = None
        played = []
        tricks, curT = [], []
        cur = [[0] * 5 for _ in range(4)]
        last, passes = turn, 0
        rows = []
        guard = 0
        w_round, pts_round = -1, 0
        while guard < 800:
            guard += 1
            ndec += 1
            if ndec > 30000:
                return [], -2, tourney, rnd  # skipped: pathological match
            hd = hands[turn]
            holds = any(c == 0 for c in hd)
            s226 = np.array(big2env.encode_state2(hands, turn, table, played, tourney,
                                                  flat_stats(cur), flat_stats(prev), 4),
                            dtype=np.float32)
            meta = torch.from_numpy(s226[156:]).to(device)  # 70-dim meta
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
            elif turn in rule_seats:
                mv = big2env.ai_choose(hd, table, rule_seats[turn])
            else:
                L = big2env.legal_moves(hd, table)
                if not L:
                    mv = None
                else:
                    toks = [tok_ids(c["cards"], 5) for c in L]
                    can_pass_b = table is not None
                    if can_pass_b:
                        toks.append(tok_ids([], 5))
                    A = torch.stack([a for a, m in toks]).to(device)
                    AM = torch.stack([m for a, m in toks]).to(device)
                    Tt, Tm = tok_tricks(tricks, curT)
                    Tt, Tm = Tt.to(device), Tm.to(device)
                    Hd, Hdm = tok_ids(hd, 13)
                    Hd, Hdm = Hd.to(device), Hdm.to(device)
                    q = np.asarray(model.qs(meta, Hd, Hdm,
                                 [a.to(device) for a, m in toks],
                                 [m.to(device) for a, m in toks],
                                 Tt, Tm))
                    if random.random() < eps:
                        if can_pass_b and random.random() < 0.1:
                            ai = len(L)
                            mv = None
                        else:
                            ai = random.randrange(len(L))
                            mv = L[ai]
                    else:
                        ai = int(np.argmax(q))
                        mv = None if (can_pass_b and ai == len(L)) else L[ai]
                    if ai >= 0:
                        ah, am = toks[ai]
                        rows.append((turn, meta.cpu(), Hd.cpu(), Hdm.cpu(),
                                     ah, am, Tt.cpu(), Tm.cpu()))
            if mv is not None:
                tmap = {0: 1, 1: 2, 2: 3, 3: 4, 4: 4}
                cur[turn][tmap[mv["type"]]] += 1
                if stat is not None:
                    stat[{0: "singles", 1: "pairs", 2: "triples"}.get(mv["type"], "fives")] += 1
                for c in mv["cards"]:
                    played.append(c)
                    curT.append(c)
                    hd.remove(c)
                table = mv
                last, passes, first = turn, 0, False
                if not hd:
                    left = [len(hands[i]) for i in range(4) if i != turn]
                    w_round = turn
                    pts_round = big2env.score_win(left)
                    break
                turn = ns4(turn)
                continue
            if table is None:
                turn = ns4(turn)
                continue
            if mv is None:
                cur[turn][0] += 1
                if stat is not None:
                    stat["passes"] += 1
            passes += 1
            if passes >= 3:
                turn, table, passes = last, None, 0
                tricks.append(curT)
                curT = []
            else:
                turn = ns4(turn)
        if w_round < 0:
            break
        rounds.append((rows, w_round, pts_round))
        tourney[w_round] += pts_round
        prev = [r[:] for r in cur]
        prev_winner = w_round
    if not rounds:
        return [], -1, tourney, 0
    mw = max(range(4), key=lambda i: tourney[i])
    out = []
    for rows, w, pts in rounds:
        for seat, meta, hid, hm, act, am, th, thm in rows:
            mterm = 1.0 if seat == mw else -1.0 / 3.0
            gain = pts if seat == w else 0.0
            mo = 0.0 if seat == w else pts / 3.0
            out.append((seat, meta, hid, hm, act, am, th, thm,
                        (gain - mo) / 39.0 + mterm * 1.0 + combo_bonus(act)
                        - breakup_penalty(hid, act)))
    # NOTE: match term weighted 1.0 here; round tiebreak folded via caller scale.
    return out, mw, tourney, rnd


def collect_match(model, device, n, eps, rule_seats=(), target=100, stat=None):
    buf_s, buf_a, buf_h, buf_g = [], [], [], []
    mwins = [0, 0, 0, 0]
    deals = 0
    skips = 0
    for _mi in range(n):
        buf, mw, tourney, rnds = play_match(model, device, eps, rule_seats, target, stat)
        if mw < 0 or len(buf[0]) == 0:
            skips += (mw == -2)
            continue
        if (_mi + 1) % 100 == 0:
            print(f"    ...{_mi + 1}/{n} matches ({_t.strftime('%H:%M:%S')}, skipped={skips})",
                  flush=True)
        mwins[mw] += 1
        deals += rnds
        S, A, H, G = buf
        buf_s.append(S)
        buf_a.append(A)
        buf_h.append(H)
        buf_g.append(G)
    return (np.concatenate(buf_s), np.concatenate(buf_a), np.concatenate(buf_h),
            np.concatenate(buf_g)), mwins, deals


def collect_match_B(model, device, n, eps, rule_seats=(), target=100, stat=None):
    M, H, Hm, A, Am, T, Tm, G = [], [], [], [], [], [], [], []
    mwins = [0, 0, 0, 0]
    deals = 0
    skips = 0
    for _mi in range(n):
        rows, mw, tourney, rnds = play_match_B(model, device, eps, rule_seats, target, stat)
        if mw < 0 or not rows:
            skips += (mw == -2)
            continue
        if (_mi + 1) % 100 == 0:
            print(f"    ...{_mi + 1}/{n} matches ({_t.strftime('%H:%M:%S')}, skipped={skips})",
                  flush=True)
        mwins[mw] += 1
        deals += rnds
        for seat, meta, hid, hm, act, am, th, thm, g in rows:
            M.append(meta.numpy() if isinstance(meta, torch.Tensor) else meta)
            H.append(hid.numpy() if isinstance(hid, torch.Tensor) else hid)
            Hm.append(hm.numpy() if isinstance(hm, torch.Tensor) else hm)
            A.append(act.numpy() if isinstance(act, torch.Tensor) else act)
            Am.append(am.numpy() if isinstance(am, torch.Tensor) else am)
            T.append(th.numpy() if isinstance(th, torch.Tensor) else th)
            Tm.append(thm.numpy() if isinstance(thm, torch.Tensor) else thm)
            G.append(g)
    import numpy as _np
    return (torch.from_numpy(_np.stack(M)).float(),
            torch.from_numpy(_np.stack(H)).long(),
            torch.from_numpy(_np.stack(Hm)),
            torch.from_numpy(_np.stack(A)).long(),
            torch.from_numpy(_np.stack(Am)),
            torch.from_numpy(_np.stack(T)).long(),
            torch.from_numpy(_np.stack(Tm)),
            torch.from_numpy(_np.array(G, dtype=_np.float32))), mwins, deals


# ================= Model C / Model D (league) =================
# C: scaled B (d=128, 8 heads, card 3L/ff512, hist 2L/ff256, T=16 tricks,
#    meta 70+24 typing -> 256). D: C + residual stream + rank-bias card
#    encoder + seat-aware trick tags + 2 aux heads (cards-left, match-winner).
# Typing centroids: models/clusters.json {scaler_mean, scaler_scale, centroids}.
# Train loops for c/d live in league.py (dmc.py main() only knows a/b).
import json as _json

TYPE_C = None  # (mean(6), scale(6), cents(8,6), tau)


def load_typing(path=None, tau=2.0):
    if path is None:
        path = os.path.join(_models_home(), "clusters.json")
    global TYPE_C
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        p = path if os.path.isabs(path) else os.path.join(here, "..", "..", path)
        with open(p) as f:
            d = _json.load(f)
        import numpy as _np
        TYPE_C = (_np.array(d["scaler_mean"]), _np.array(d["scaler_scale"]),
                  _np.array(d["centroids"]), float(tau))
        print("typing centroids loaded:", p)
    except Exception as e:
        TYPE_C = None
        print("typing OFF (uniform fallback):", e)
    return TYPE_C


def type_weights(ts4, turn):
    # Soft 8-cluster assignment for the 3 OPPONENTS in me-centric order
    # (next, across, prev). Returns (3,8) float32. Uniform if no centroids.
    import numpy as _np
    order = [(turn + 1) % 4, (turn + 2) % 4, (turn + 3) % 4]
    F = []
    for s in order:
        t = ts4[s]
        plays = max(1, t["plays"])
        leads = max(1, t["leads"])
        follows = max(0, t["plays"] - t["leads"])
        F.append([t["passes"] / max(1, t["passes"] + follows),
                  t["five_leads"] / leads,
                  t["pairs"] / plays,
                  t["triples"] / plays,
                  t["twos"] / plays,
                  t["shed"] / max(1, t["passes"] + t["plays"])])
    F = _np.array(F, dtype=_np.float32)
    if TYPE_C is None:
        return _np.full((3, 8), 1.0 / 8.0, dtype=_np.float32)
    mu, sc, C, tau = TYPE_C
    Z = (F - mu) / sc
    d2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    d2 = d2 - d2.min(-1, keepdims=True)  # shift: identical softmax, no underflow
    e = _np.exp(-d2 / tau)
    return (e / e.sum(-1, keepdims=True)).astype(_np.float32)


class RankBiasLayer(nn.Module):
    # Transformer encoder layer with learned rank-distance bias:
    # score[h,i,j] += table[h, |rank_i - rank_j|]. Card sets only.
    def __init__(self, d, heads, ff):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.rank_table = nn.Parameter(torch.zeros(heads, 13))
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)

    def forward(self, x, rank_ids, pad_mask):
        # x (..., N, d); rank_ids (..., N) 0..12, 13=PAD; pad_mask (..., N).
        N = x.shape[-2]
        B = x.shape[:-2]
        qkv = self.qkv(x).view(*B, N, 3, self.heads, self.dh)
        q, k, v = qkv.unbind(dim=-3)
        q = q.transpose(-3, -2)
        k = k.transpose(-3, -2)
        v = v.transpose(-3, -2)
        sc = (q @ k.transpose(-1, -2)) / (self.dh ** 0.5)
        rd = (rank_ids.unsqueeze(-1) - rank_ids.unsqueeze(-2)).abs().clamp(max=12)
        pad = (rank_ids == 13)
        rd = rd.masked_fill(pad.unsqueeze(-1) | pad.unsqueeze(-2), 0)
        bias = self.rank_table[:, rd].movedim(0, -3)
        sc = sc + bias.to(sc.dtype)
        km = pad_mask.unsqueeze(-2).unsqueeze(-3)
        allpad = km.all(dim=-1, keepdim=True)
        sc = sc.masked_fill(km & ~allpad, float("-inf"))
        a = torch.softmax(sc, dim=-1)
        o = (a @ v).transpose(-3, -2).reshape(*B, N, -1)
        x = self.n1(x + self.out(o))
        return self.n2(x + self.ff(x))


class ModelC(nn.Module):
    # Scaled-up B + opponent typing. ~880K params.
    def __init__(self, d=128, heads=8, card_layers=3, card_ff=512,
                 hist_layers=2, hist_ff=256, ntricks=16, maxcards=13):
        super().__init__()
        self.d = d
        self.ntricks = ntricks
        self.maxcards = maxcards
        self.rank_emb = nn.Embedding(13, d // 2)
        self.suit_emb = nn.Embedding(4, d // 2)
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads,
                                          dim_feedforward=card_ff,
                                          batch_first=True, dropout=0.0)
        self.card_tr = nn.TransformerEncoder(enc, num_layers=card_layers)
        henc = nn.TransformerEncoderLayer(d_model=d, nhead=heads,
                                           dim_feedforward=hist_ff,
                                           batch_first=True, dropout=0.0)
        self.hist_tr = nn.TransformerEncoder(henc, num_layers=hist_layers)
        self.type_emb = nn.Embedding(8, 8)
        self.meta_tower = nn.Linear(70 + 24, 256)
        self.q_head = nn.Linear(128 + 128 + 128 + 256, 1)
        self.v_head = nn.Linear(128 + 128 + 256, 1)

    def tok(self, idx):
        idx = idx.clamp(min=0)
        r = (idx // 4).clamp(max=12)
        s_ = (idx % 4).clamp(max=3)
        return torch.cat([self.rank_emb(r), self.suit_emb(s_)], dim=-1)

    def encode_cards(self, idx, mask):
        if bool(mask.all()):
            return torch.zeros(*idx.shape[:-1], self.d, device=idx.device,
                               dtype=self.rank_emb.weight.dtype)
        x = self.tok(idx)
        x = self.card_tr(x, src_key_padding_mask=mask)
        x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        keep = (~mask).float().unsqueeze(-1).clamp(min=0.0)
        denom = keep.sum(dim=-2).clamp(min=1.0)
        return (x * keep).sum(dim=-2) / denom

    def forward(self, meta, hand, hand_mask, acts, acts_mask, tricks, tricks_mask):
        # meta (...,94) = [meta70 | typesoft (3,8)]; tricks (...,16,13).
        m70 = meta[..., :70]
        tw = meta[..., 70:].reshape(*meta.shape[:-1], 3, 8)
        te = (tw @ self.type_emb.weight).reshape(*meta.shape[:-1], 24)
        me = torch.relu(self.meta_tower(torch.cat([m70, te], dim=-1)))
        he = self.encode_cards(hand, hand_mask)
        B = he.shape[:-1]
        L = acts.shape[-2]
        Af = acts.reshape(-1, acts.shape[-1])
        AMf = acts_mask.reshape(-1, acts_mask.shape[-1])
        ae = self.encode_cards(Af, AMf).view(*B, L, -1)
        Tf = tricks.reshape(-1, tricks.shape[-1])
        TMf = tricks_mask.reshape(-1, tricks_mask.shape[-1])
        te_ = self.encode_cards(Tf, TMf).view(*B, self.ntricks, -1)
        hm = tricks_mask.all(dim=-1)
        allpad = hm.all(dim=-1, keepdim=True)
        hm = hm & ~allpad
        tseq = self.hist_tr(te_, src_key_padding_mask=hm)
        hv = tseq[..., -1, :]
        he_b = he.unsqueeze(-2).expand(*B, L, -1)
        me_b = me.unsqueeze(-2).expand(*B, L, -1)
        hv_b = hv.unsqueeze(-2).expand(*B, L, -1)
        q = self.q_head(torch.cat([he_b, ae, hv_b, me_b], dim=-1)).squeeze(-1)
        v = self.v_head(torch.cat([he, hv, me], dim=-1)).squeeze(-1)
        return q, v

    def qs(self, meta, hand_ids, hand_mask, acts_ids, acts_masks, trick_ids, trick_mask):
        with torch.no_grad():
            A = torch.stack(acts_ids).unsqueeze(0)
            AM = torch.stack(acts_masks).unsqueeze(0)
            H = hand_ids.unsqueeze(0)
            Hm = hand_mask.unsqueeze(0)
            Mm = meta.unsqueeze(0)
            Tt = trick_ids.unsqueeze(0)
            Tm = trick_mask.unsqueeze(0)
            q, _ = self.forward(Mm, H, Hm, A, AM, Tt, Tm)
            return q[0].cpu()


class ModelD(nn.Module):
    # C + residual stream + rank-bias encoder + seat-aware tags + 2 aux heads.
    # ~904K params. Aux heads are training-only (deleted at export).
    def __init__(self, d=128, heads=8, card_layers=3, card_ff=512,
                 hist_layers=2, hist_ff=256, ntricks=16, maxcards=13):
        super().__init__()
        self.d = d
        self.heads = heads
        self.ntricks = ntricks
        self.maxcards = maxcards
        self.rank_emb = nn.Embedding(13, d // 2)
        self.suit_emb = nn.Embedding(4, d // 2)
        self.card_tr = nn.ModuleList([RankBiasLayer(d, heads, card_ff)
                                      for _ in range(card_layers)])
        henc = nn.TransformerEncoderLayer(d_model=d, nhead=heads,
                                           dim_feedforward=hist_ff,
                                           batch_first=True, dropout=0.0)
        self.hist_tr = nn.TransformerEncoder(henc, num_layers=hist_layers)
        self.type_emb = nn.Embedding(8, 8)
        self.tag_proj = nn.Linear(d + 11, d)
        self.meta_tower = nn.Linear(70 + 24, 256)
        self.q_head = nn.Linear(128 + 128 + 128 + 128 + 256, 1)
        self.v_head = nn.Linear(128 + 128 + 256, 1)
        self.cards_head = nn.Linear(128 + 128 + 256, 4)
        self.mwin_head = nn.Linear(128 + 128 + 256, 4)

    def tok(self, idx):
        idx = idx.clamp(min=0)
        r = (idx // 4).clamp(max=12)
        s_ = (idx % 4).clamp(max=3)
        return torch.cat([self.rank_emb(r), self.suit_emb(s_)], dim=-1)

    def encode_cards(self, idx, mask):
        if bool(mask.all()):
            return torch.zeros(*idx.shape[:-1], self.d, device=idx.device,
                               dtype=self.rank_emb.weight.dtype)
        x = self.tok(idx)
        rank_ids = (idx // 4).clamp(max=13)
        for layer in self.card_tr:
            x = layer(x, rank_ids, mask)
        x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        keep = (~mask).float().unsqueeze(-1).clamp(min=0.0)
        denom = keep.sum(dim=-2).clamp(min=1.0)
        return (x * keep).sum(dim=-2) / denom

    def forward(self, meta, hand, hand_mask, acts, acts_mask, res, res_mask,
                tricks, tricks_mask, tags):
        # acts/res (...,L,5/12); tricks (...,T,13); tags (...,T,11) float.
        m70 = meta[..., :70]
        tw = meta[..., 70:].reshape(*meta.shape[:-1], 3, 8)
        te = (tw @ self.type_emb.weight).reshape(*meta.shape[:-1], 24)
        me = torch.relu(self.meta_tower(torch.cat([m70, te], dim=-1)))
        he = self.encode_cards(hand, hand_mask)
        B = he.shape[:-1]
        L = acts.shape[-2]
        Af = acts.reshape(-1, acts.shape[-1])
        AMf = acts_mask.reshape(-1, acts_mask.shape[-1])
        ae = self.encode_cards(Af, AMf).view(*B, L, -1)
        Rf = res.reshape(-1, res.shape[-1])
        RMf = res_mask.reshape(-1, res_mask.shape[-1])
        re = self.encode_cards(Rf, RMf).view(*B, L, -1)
        Tf = tricks.reshape(-1, tricks.shape[-1])
        TMf = tricks_mask.reshape(-1, tricks_mask.shape[-1])
        te_ = self.encode_cards(Tf, TMf).view(*B, self.ntricks, -1)
        te2 = torch.relu(self.tag_proj(torch.cat([te_, tags], dim=-1)))
        hm = tricks_mask.all(dim=-1)
        allpad = hm.all(dim=-1, keepdim=True)
        hm = hm & ~allpad
        tseq = self.hist_tr(te2, src_key_padding_mask=hm)
        hv = tseq[..., -1, :]
        he_b = he.unsqueeze(-2).expand(*B, L, -1)
        me_b = me.unsqueeze(-2).expand(*B, L, -1)
        hv_b = hv.unsqueeze(-2).expand(*B, L, -1)
        q = self.q_head(torch.cat([he_b, ae, re, hv_b, me_b], dim=-1)).squeeze(-1)
        sv = torch.cat([he, hv, me], dim=-1)
        v = self.v_head(sv).squeeze(-1)
        cards = self.cards_head(sv)
        mwin = self.mwin_head(sv)
        return q, v, cards, mwin

    def qs(self, meta, hand_ids, hand_mask, acts_ids, acts_masks, res_ids,
           res_masks, trick_ids, trick_mask, tags):
        with torch.no_grad():
            A = torch.stack(acts_ids).unsqueeze(0)
            AM = torch.stack(acts_masks).unsqueeze(0)
            R = torch.stack(res_ids).unsqueeze(0)
            RM = torch.stack(res_masks).unsqueeze(0)
            H = hand_ids.unsqueeze(0)
            Hm = hand_mask.unsqueeze(0)
            Mm = meta.unsqueeze(0)
            Tt = trick_ids.unsqueeze(0)
            Tm = trick_mask.unsqueeze(0)
            Tg = tags.unsqueeze(0)
            q, _, _, _ = self.forward(Mm, H, Hm, A, AM, R, RM, Tt, Tm, Tg)
            return q[0].cpu()


def new_tstats():
    return [{"plays": 0, "leads": 0, "five_leads": 0, "pairs": 0,
             "triples": 0, "singles": 0, "twos": 0, "shed": 0,
             "passes": 0} for _ in range(4)]


def upd_tstats(ts, turn, mv, lead, passed):
    t = ts[turn]
    if passed:
        t["passes"] += 1
        return
    t["plays"] += 1
    t["shed"] += len(mv["cards"])
    if lead:
        t["leads"] += 1
    ty = mv["type"]
    if ty == 0:
        t["singles"] += 1
    elif ty == 1:
        t["pairs"] += 1
    elif ty == 2:
        t["triples"] += 1
    else:
        if len(mv["cards"]) == 5 and lead:
            t["five_leads"] += 1
    if any((c // 4) == 12 for c in mv["cards"]):
        t["twos"] += 1


def trick_tags(tmeta, cur_meta, turn, T):
    # tmeta: [(lead, {passers}, winner)] completed; cur_meta: (lead, {passers}).
    # me-centric: rel = (seat - turn) % 4. 11 dims: leader 4 + passflags 3 + winner 4.
    import numpy as _np
    seq = list(tmeta) + [(cur_meta[0], cur_meta[1], None)]
    seq = seq[-T:]
    while len(seq) < T:
        seq = [(None, set(), None)] + seq
    out = _np.zeros((T, 11), dtype=_np.float32)
    for i, (lead, ps, w) in enumerate(seq[-T:]):
        if lead is None and not ps and w is None:
            continue
        if lead is not None:
            out[i, (lead - turn) % 4] = 1.0
        for p in ps:
            r = (p - turn) % 4
            if r in (1, 2, 3):
                out[i, 3 + r] = 1.0
        if w is not None:
            out[i, 7 + (w - turn) % 4] = 1.0
    return out


def res_ids(hand, cards, n=12):
    left = [c for c in hand if c not in set(cards)]
    return tok_ids(left, n)


# All-PAD action tokens = the explicit PASS candidate (arch b/c/d only).
PASS_TOK = None  # set per call (tok_ids([], 5))


def _T_inputs(arch, s226, turn, ts, hd, L, tricks, curT, tmeta, cur_meta,
              can_pass=False):
    # Shared per-decision input builder for arch b/c/d. Returns dict of tensors
    # on CPU (caller moves to device). Typing/tags/residual only for c/d.
    # can_pass appends the PASS candidate (all-PAD toks, full-hand residual).
    import numpy as _np
    T = 16 if arch in ("c", "d") else 8
    d = {"s226": s226}
    if arch == "b":
        d["meta"] = s226[156:]
    else:
        tw = type_weights(ts, turn)
        d["meta"] = _np.concatenate([s226[156:], tw.reshape(-1)]).astype(_np.float32)
    d["hand"] = tok_ids(hd, 13)
    d["toks"] = [tok_ids(c["cards"], 5) for c in L]
    if can_pass:
        assert arch in ("b", "c", "d"), "pass candidate is transformer-only"
        d["toks"].append(tok_ids([], 5))
    tt = tok_tricks(tricks, curT, T=T)
    d["tricks"] = tt
    if arch == "d":
        d["res"] = [res_ids(hd, c["cards"]) for c in L]
        if can_pass:
            d["res"].append(res_ids(hd, []))
        d["tags"] = trick_tags(tmeta, cur_meta, turn, T)
    return d


def _T_greedy(arch, model, inp, device):
    import numpy as _np
    to = lambda t: t.to(device)
    if arch == "a":
        raise ValueError("use QNet.qs path for arch a")
    if arch == "b":
        A = torch.stack([a for a, m in inp["toks"]])
        AM = torch.stack([m for a, m in inp["toks"]])
        Hd, Hdm = inp["hand"]
        Tt, Tm = inp["tricks"]
        return _np.asarray(model.qs(to(torch.from_numpy(inp["meta"])), to(Hd),
                                     to(Hdm), [to(a) for a in A],
                                     [to(m) for m in AM], to(Tt), to(Tm)))
    if arch == "c":
        A = torch.stack([a for a, m in inp["toks"]])
        AM = torch.stack([m for a, m in inp["toks"]])
        Hd, Hdm = inp["hand"]
        Tt, Tm = inp["tricks"]
        return _np.asarray(model.qs(to(torch.from_numpy(inp["meta"])), to(Hd),
                                     to(Hdm), [to(a) for a in A],
                                     [to(m) for m in AM], to(Tt), to(Tm)))
    A = torch.stack([a for a, m in inp["toks"]])
    AM = torch.stack([m for a, m in inp["toks"]])
    R = torch.stack([a for a, m in inp["res"]])
    RM = torch.stack([m for a, m in inp["res"]])
    Hd, Hdm = inp["hand"]
    Tt, Tm = inp["tricks"]
    Tg = torch.from_numpy(inp["tags"]).to(device)
    return _np.asarray(model.qs(to(torch.from_numpy(inp["meta"])), to(Hd), to(Hdm),
                                 [to(a) for a in A], [to(m) for m in AM],
                                 [to(a) for a in R], [to(m) for m in RM],
                                 to(Tt), to(Tm), Tg))


def play_game_T(model, arch, device, eps, rule_seats=()):
    # Single deal for transformer archs (b/c/d). Returns rows + winner/pts.
    # Row: (seat, meta, hid, hm, act, am, res, rm, T, Tm, tags, g, cards, mwin=-1).
    import numpy as _np
    hands = [sorted(h) for h in big2env.deal4()]
    turn = big2env.find_leader(hands)
    first = True
    table, played, tricks, curT = None, [], [], []
    cur = [[0] * 5 for _ in range(4)]
    ts = new_tstats()
    tmeta, tlead, tpass, new_trick = [], None, set(), True
    last, passes = turn, 0
    rows = []
    guard, w, pts = 0, -1, 0
    to = lambda t: t.to(device)
    while guard < 20000:
        guard += 1
        hd = hands[turn]
        holds = any(c == 0 for c in hd)
        mv, ai, lead = None, -1, table is None
        if first and holds:
            if table is None:
                mv = {"type": 0, "five_kind": 0, "cards": [0]}
                ai = -2
            else:
                mv = big2env.ai_choose(hd, table, 0)
                has = mv is not None and 0 in mv["cards"]
                if mv is not None and not has:
                    s3 = {"type": 0, "five_kind": 0, "cards": [0]}
                    mv = s3 if big2env.beats(s3, table) else None
        elif turn in rule_seats:
            mv = big2env.ai_choose(hd, table, rule_seats[turn])
        else:
            L = big2env.legal_moves(hd, table)
            if not L:
                mv = None
            else:
                s226 = _np.array(big2env.encode_state2(hands, turn, table, played,
                                  [0, 0, 0, 0], flat_stats(cur), flat_stats(cur), 4),
                                  dtype=_np.float32)
                can_pass = table is not None and arch in ("b", "c", "d")
                inp = _T_inputs(arch, s226, turn, ts, hd, L, tricks, curT,
                                 tmeta, (tlead, tpass), can_pass)
                if random.random() < eps:
                    if can_pass and random.random() < 0.1:
                        ai = len(L)
                        mv = None
                    else:
                        ai = random.randrange(len(L))
                        mv = L[ai]
                else:
                    q = _T_greedy(arch, model, inp, device)
                    ai = int(_np.argmax(q))
                    mv = None if (can_pass and ai == len(L)) else L[ai]
                if ai >= 0:
                    ah, am = inp["toks"][ai]
                    if arch == "d":
                        rh, rm = inp["res"][ai]
                    else:
                        rh, rm = tok_ids([], 12)
                    Hd, Hdm = tok_ids(hd, 13)
                    T = 16 if arch in ("c", "d") else 8
                    Tt, Tm = tok_tricks(tricks, curT, T=T)
                    meta = inp["meta"]
                    tg = inp.get("tags", _np.zeros((T, 11), dtype=_np.float32))
                    left = _np.array([len(hands[i]) for i in range(4)],
                                     dtype=_np.float32) / 13.0
                    rows.append((turn, meta, Hd.numpy(), Hdm.numpy(), ah.numpy(),
                                 am.numpy(), rh.numpy(), rm.numpy(), Tt.numpy(),
                                 Tm.numpy(), tg, left))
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
                left = [len(hands[i]) for i in range(4) if i != turn]
                w = turn
                pts = big2env.score_win(left)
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
    out = []
    for seat, meta, hid, hm, act, am, rh, rm, th, thm, tg, left in rows:
        gain = pts if seat == w else 0.0
        mo = 0.0 if seat == w else pts / 3.0
        out.append((seat, meta, hid, hm, act, am, rh, rm, th, thm, tg,
                    (gain - mo) / 39.0, left, -1))
    return out, w, pts


def collect_T(model, arch, device, n, eps, rule_seats=()):
    import numpy as _np
    M, H, Hm, A, Am, R, Rm, T, Tm, Tg, G, Cd, Mw = ([] for _ in range(13))
    wins = [0, 0, 0, 0]
    for _ in range(n):
        rows, w, pts = play_game_T(model, arch, device, eps, rule_seats)
        if w < 0:
            continue
        wins[w] += 1
        for row in rows:
            (seat, meta, hid, hm, act, am, rh, rm, th, thm, tg, g, left, mw) = row
            M.append(meta)
            H.append(hid)
            Hm.append(hm)
            A.append(act)
            Am.append(am)
            R.append(rh)
            Rm.append(rm)
            T.append(th)
            Tm.append(thm)
            Tg.append(tg)
            G.append(g)
            Cd.append(left)
            Mw.append(mw)
    return (torch.from_numpy(_np.stack(M)).float(), torch.from_numpy(_np.stack(H)).long(),
            torch.from_numpy(_np.stack(Hm)), torch.from_numpy(_np.stack(A)).long(),
            torch.from_numpy(_np.stack(Am)), torch.from_numpy(_np.stack(R)).long(),
            torch.from_numpy(_np.stack(Rm)), torch.from_numpy(_np.stack(T)).long(),
            torch.from_numpy(_np.stack(Tm)), torch.from_numpy(_np.stack(Tg)).float(),
            torch.from_numpy(_np.array(G, dtype=_np.float32)),
            torch.from_numpy(_np.stack(Cd)).float(),
            torch.from_numpy(_np.array(Mw, dtype=_np.int64))), wins


def play_match_CD(model, arch, device, eps, rule_seats=(), target=100, stat=None):
    # Full match for arch c/d. Row adds match-winner label mw.
    import numpy as _np
    tourney = [0, 0, 0, 0]
    prev = [[0] * 5 for _ in range(4)]
    rounds = []
    prev_winner = None
    rnd, ndec = 0, 0
    to = lambda t: t.to(device)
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
        rows = []
        guard, w_round, pts_round = 0, -1, 0
        while guard < 800:
            guard += 1
            ndec += 1
            if ndec > 30000:
                return [], -2, tourney, rnd
            hd = hands[turn]
            holds = any(c == 0 for c in hd)
            mv, ai, lead = None, -1, table is None
            if first and holds:
                if table is None:
                    mv = {"type": 0, "five_kind": 0, "cards": [0]}
                    ai = -2
                else:
                    mv = big2env.ai_choose(hd, table, 0)
                    has = mv is not None and 0 in mv["cards"]
                    if mv is not None and not has:
                        s3 = {"type": 0, "five_kind": 0, "cards": [0]}
                        mv = s3 if big2env.beats(s3, table) else None
            elif turn in rule_seats:
                mv = big2env.ai_choose(hd, table, rule_seats[turn])
            else:
                L = big2env.legal_moves(hd, table)
                if not L:
                    mv = None
                else:
                    s226 = _np.array(big2env.encode_state2(hands, turn, table, played,
                                      tourney, flat_stats(cur), flat_stats(prev), 4),
                                      dtype=_np.float32)
                    can_pass = table is not None and arch in ("b", "c", "d")
                    inp = _T_inputs(arch, s226, turn, ts, hd, L, tricks, curT,
                                     tmeta, (tlead, tpass), can_pass)
                    if random.random() < eps:
                        if can_pass and random.random() < 0.1:
                            ai = len(L)
                            mv = None
                        else:
                            ai = random.randrange(len(L))
                            mv = L[ai]
                    else:
                        q = _T_greedy(arch, model, inp, device)
                        ai = int(_np.argmax(q))
                        mv = None if (can_pass and ai == len(L)) else L[ai]
                    if ai >= 0:
                        ah, am = inp["toks"][ai]
                        if arch == "d":
                            rh, rm = inp["res"][ai]
                        else:
                            rh, rm = tok_ids([], 12)
                        Hd, Hdm = tok_ids(hd, 13)
                        Tt, Tm = tok_tricks(tricks, curT, T=16)
                        tg = inp.get("tags", _np.zeros((16, 11), dtype=_np.float32))
                        left = _np.array([len(hands[i]) for i in range(4)],
                                         dtype=_np.float32) / 13.0
                        rows.append((turn, inp["meta"], Hd.numpy(), Hdm.numpy(),
                                     ah.numpy(), am.numpy(), rh.numpy(), rm.numpy(),
                                     Tt.numpy(), Tm.numpy(), tg, left))
            if mv is not None:
                tmap = {0: 1, 1: 2, 2: 3, 3: 4, 4: 4}
                cur[turn][tmap[mv["type"]]] += 1
                if stat is not None:
                    stat[{0: "singles", 1: "pairs", 2: "triples"}.get(mv["type"], "fives")] += 1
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
                    left = [len(hands[i]) for i in range(4) if i != turn]
                    w_round = turn
                    pts_round = big2env.score_win(left)
                    break
                turn = ns4(turn)
                continue
            if table is None:
                turn = ns4(turn)
                continue
            if mv is None:
                cur[turn][0] += 1
                if stat is not None:
                    stat["passes"] += 1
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
        if w_round < 0:
            break
        rounds.append((rows, w_round, pts_round))
        tourney[w_round] += pts_round
        prev = [r[:] for r in cur]
        prev_winner = w_round
    if not rounds:
        return [], -1, tourney, 0
    mw = max(range(4), key=lambda i: tourney[i])
    out = []
    for rows, w, pts in rounds:
        for seat, meta, hid, hm, act, am, rh, rm, th, thm, tg, left in rows:
            mterm = 1.0 if seat == mw else -1.0 / 3.0
            gain = pts if seat == w else 0.0
            mo = 0.0 if seat == w else pts / 3.0
            out.append((seat, meta, hid, hm, act, am, rh, rm, th, thm, tg,
                        (gain - mo) / 39.0 + mterm * 1.0 + combo_bonus(act)
                        - breakup_penalty(hid, act), left, mw))
    return out, mw, tourney, rnd


def collect_match_CD(model, arch, device, n, eps, rule_seats=(), target=100, stat=None):
    import numpy as _np
    M, H, Hm, A, Am, R, Rm, T, Tm, Tg, G, Cd, Mw = ([] for _ in range(13))
    mwins = [0, 0, 0, 0]
    deals, skips = 0, 0
    for _mi in range(n):
        rows, mw, tourney, rnds = play_match_CD(model, arch, device, eps,
                                                rule_seats, target, stat)
        if mw < 0 or not rows:
            skips += (mw == -2)
            continue
        if (_mi + 1) % 100 == 0:
            print(f"    ...{_mi + 1}/{n} matches ({_t.strftime('%H:%M:%S')}, skipped={skips})",
                  flush=True)
        mwins[mw] += 1
        deals += rnds
        for row in rows:
            (seat, meta, hid, hm, act, am, rh, rm, th, thm, tg, g, left, w) = row
            M.append(meta)
            H.append(hid)
            Hm.append(hm)
            A.append(act)
            Am.append(am)
            R.append(rh)
            Rm.append(rm)
            T.append(th)
            Tm.append(thm)
            Tg.append(tg)
            G.append(g)
            Cd.append(left)
            Mw.append(w)
    return (torch.from_numpy(_np.stack(M)).float(), torch.from_numpy(_np.stack(H)).long(),
            torch.from_numpy(_np.stack(Hm)), torch.from_numpy(_np.stack(A)).long(),
            torch.from_numpy(_np.stack(Am)), torch.from_numpy(_np.stack(R)).long(),
            torch.from_numpy(_np.stack(Rm)), torch.from_numpy(_np.stack(T)).long(),
            torch.from_numpy(_np.stack(Tm)), torch.from_numpy(_np.stack(Tg)).float(),
            torch.from_numpy(_np.array(G, dtype=_np.float32)),
            torch.from_numpy(_np.stack(Cd)).float(),
            torch.from_numpy(_np.array(Mw, dtype=_np.int64))), mwins, deals


# ================= Parallel actor farm =================
# farm() splits a collection job over K spawned workers (spawn method,
# CUDA-safe). Each worker rebuilds the model from a state_dict, runs the
# EXISTING serial collector on its shard, returns CPU tensors. Parent cats.
# actors=1 calls the serial path directly (bit-identical behavior).
import torch.multiprocessing as _mp


def _farm_shard(job):
    # job: (arch, state_dict, kind, n, seed, eps, rule_seats, target)
    import random as _r
    import torch as _t
    (arch, state_dict, kind, n, seed, eps, rule_seats, target) = job
    _t.manual_seed(seed)
    _r.seed(seed)
    device = _t.device("cuda" if _t.cuda.is_available() else "cpu")
    _t.set_num_threads(2)
    cls = {"a": QNet, "b": ModelB, "c": ModelC, "d": ModelD}[arch]
    model = cls().to(device)
    model.load_state_dict({k: v.to(device) for k, v in state_dict.items()})
    model.eval()
    stat = {}
    with _t.no_grad():
        _tt = lambda t: t.cpu() if _t.is_tensor(t) else _t.from_numpy(t)
        if kind == "deal_a":
            buf, wins = collect(model, device, n, eps, rule_seats)
            return ([_tt(t) for t in buf], wins, None, None)
        if kind == "deal_t":
            buf, wins = collect_T(model, arch, device, n, eps, rule_seats)
            return ([_tt(t) for t in buf], wins, None, None)
        stat = {"passes": 0, "singles": 0, "pairs": 0, "triples": 0, "fives": 0}
        if kind == "match_a":
            buf, mwins, deals = collect_match(
                model, device, n, eps, rule_seats, target, stat)
            return ([_tt(t) for t in buf], mwins, deals, stat)
        if kind == "match_b":
            buf, mwins, deals = collect_match_B(
                model, device, n, eps, rule_seats, target, stat)
            return ([_tt(t) for t in buf], mwins, deals, stat)
        if kind == "match_cd":
            buf, mwins, deals = collect_match_CD(
                model, arch, device, n, eps, rule_seats, target, stat)
            return ([_tt(t) for t in buf], mwins, deals, stat)
    raise ValueError(kind)


def farm(arch, model, kind, n, actors, seed0, eps, rule_seats=(), target=100,
         stat=None):
    """Parallel collect. Returns EXACTLY what the serial collector returns."""
    import torch as _t
    if actors <= 1:
        dev = next(model.parameters()).device
        if kind == "deal_a":
            return collect(model, dev, n, eps, rule_seats)
        if kind == "deal_t":
            return collect_T(model, arch, dev, n, eps, rule_seats)
        if kind == "match_a":
            return collect_match(model, dev, n, eps, rule_seats, target, stat)
        if kind == "match_b":
            return collect_match_B(model, dev, n, eps, rule_seats, target, stat)
        if kind == "match_cd":
            return collect_match_CD(model, arch, dev, n, eps, rule_seats, target, stat)
        raise ValueError(kind)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    base = n // actors
    rem = n % actors
    jobs = []
    for i in range(actors):
        ni = base + (1 if i < rem else 0)
        jobs.append((arch, state, kind, ni, seed0 + i, eps, rule_seats, target))
    ctx = _mp.get_context("spawn")
    with ctx.Pool(actors) as pool:
        parts = pool.map(_farm_shard, jobs)
    nbuf = len(parts[0][0])
    cat = []
    for j in range(nbuf):
        ts = [p[0][j] for p in parts]
        cat.append(_t.cat(ts, dim=0) if ts[0].dim() > 0 else ts[0])
    wins = [0, 0, 0, 0]
    deals = 0
    for _, w, d, st in parts:
        for i in range(4):
            wins[i] += w[i]
        if d:
            deals += d
        if st and stat is not None:
            for k, v in st.items():
                stat[k] = stat.get(k, 0) + v
    buf = tuple(cat)
    if kind.startswith("deal"):
        return buf, wins
    return buf, wins, deals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--eps", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--m1", default="",
                        help="warm-start .pt (M3c-shaped; surgery-copied, else fresh)")
    ap.add_argument("--warm-state", default="")
    ap.add_argument("--match", type=int, default=1,
                    help="1 = full matches to --target (default), 0 = single deals")
    ap.add_argument("--model", choices=["a", "b"], default="a",
                    help="a = M3c MLP+embeddings (92k), b = M3d transformer (~177k)")
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(_DEF_MODELS, "m3_q.pt"))
    ap.add_argument("--lr-schedule", choices=["none", "cosine"], default="none",
                        help="cosine: linear warmup (r0) + cosine decay + plateau backoff")
    ap.add_argument("--rounds", type=int, default=1,
                    help="collect->train->eval cycles; checkpoint each round")
    ap.add_argument("--eval-deals", type=int, default=20)
    ap.add_argument("--eval-matches", type=int, default=3)
    ap.add_argument("--compile", type=int, default=0,
                    help="1 = torch.compile(model.forward) for faster collect/eval")
    ap.add_argument("--actors", type=int, default=2,
                    help="parallel collect workers (1 = serial, bit-identical)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, "games:", a.games)
    torch.manual_seed(0)
    random.seed(0)
    if a.model == "b":
        model = ModelB().to(device)
        print("ModelB transformer: from scratch (no compatible warm start)")
    else:
        model = QNet().to(device)
        warm = a.warm_state or a.m1
        if a.warm_state and not os.path.exists(a.warm_state):
            print("FATAL: warm-state missing:", a.warm_state)
            raise SystemExit(1)
        if warm:
            model.load_state_tower(warm, device)
        else:
            print("no warm start, from scratch")
    if a.compile:
        import torch._dynamo as _dyn
        _dyn.config.cache_size_limit = 64
        model.forward = torch.compile(model.forward, dynamic=True)
        print("torch.compile on (dynamic shapes)")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loss_fn = nn.MSELoss()

    log = RunLogger(a.out + ".jsonl")
    log.log(event="config", games=a.games, epochs=a.epochs, batch=a.batch,
            eps=a.eps, lr=a.lr, warm=(a.warm_state or a.m1 or "scratch"),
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
        # LR: flat unless --lr-schedule cosine (warmup + cosine + plateau backoff).
        if a.lr_schedule == "cosine":
            lr_now = lr_schedule(a.lr, rnd, a.rounds, sched_best, sched_stag) * sched_extra
            lr_now = max(lr_now, 1e-6)
            for pg in opt.param_groups:
                pg["lr"] = lr_now
        else:
            lr_now = a.lr
        stat = {"passes": 0, "singles": 0, "pairs": 0, "triples": 0, "fives": 0}
        if a.model == "b":
            (MB, HB, HBm, AB, ABm, TB, TBm, G), mwins, deals = farm(
                "b", model, "match_b", a.games, a.actors, rnd * 7919 + 13,
                eps_now, (), a.target, stat)
            total_games += deals
            MB = MB.to(device); HB = HB.to(device); HBm = HBm.to(device)
            AB = AB.to(device); ABm = ABm.to(device)
            TB = TB.to(device); TBm = TBm.to(device); G = G.to(device)
            log.log(event="collect", round=rnd, model="b", matches=a.games, deals=deals,
                    rows=len(G), mwins=mwins, behav=stat,
                    secs=round(_t.time() - _t0, 1))
            print(f"[r{rnd}] B collected {len(G)} rows from {a.games} matches "
                  f"({deals} deals), wins={mwins}, {stat}")
        elif a.match:
            (S, A, H, G), mwins, deals = farm(
                "a", model, "match_a", a.games, a.actors, rnd * 7919 + 13,
                eps_now, (), a.target, stat)
            total_games += deals
            log.log(event="collect", round=rnd, model="a", matches=a.games, deals=deals,
                    rows=len(G), mwins=mwins, behav=stat,
                    secs=round(_t.time() - _t0, 1))
            print(f"[r{rnd}] collected {len(G)} rows from {a.games} matches "
                  f"({deals} deals), match wins={mwins}, {stat}")
        else:
            (S, A, H, G), wins = farm(
                "a", model, "deal_a", a.games, a.actors, rnd * 7919 + 13,
                eps_now)
            total_games += a.games
            log.log(event="collect", round=rnd, model="a", games=a.games, rows=len(G),
                    wins=wins, secs=round(_t.time() - _t0, 1))
            print(f"[r{rnd}] collected {len(G)} rows, seat wins={wins}")
        if a.model != "b":
            _cv = lambda x: x.to(device) if torch.is_tensor(x) else torch.from_numpy(x).to(device)
            S = _cv(S)
            A = _cv(A)
            H = _cv(H)
            G = _cv(G)
        _t2 = _t.time()
        for ep in range(a.epochs):
            perm = torch.randperm(len(G))
            tot = 0.0
            nb = 0
            for i in range(0, len(G), a.batch):
                b = perm[i : i + a.batch]
                opt.zero_grad()
                if a.model == "b":
                    q, v = model(MB[b], HB[b], HBm[b], AB[b].unsqueeze(1), ABm[b].unsqueeze(1), TB[b], TBm[b])
                    q = q.squeeze(-1)
                else:
                    q, v = model(S[b], A[b], H[b])
                loss = loss_fn(q, G[b]) + 0.5 * loss_fn(v, G[b])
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
        # Eval: deal wins (A only) + match wins, policy seat 0 vs 3x rule-L1.
        model.eval()
        w0, N = 0, a.eval_deals
        if a.model != "b":
            for _ in range(N):
                _, w, _ = play_game(model, device, 0.0, rule_seats={1: 1, 2: 1, 3: 1})
                if w == 0:
                    w0 += 1
            print(f"[r{rnd}] eval deal-vs-rule1: {w0}/{N} = {w0 / N:.2f} (fair 0.25)")
        else:
            print(f"[r{rnd}] eval deal: n/a for transformer (match eval only)")
        model.train()
        mw0, mwN, mdeals = 0, a.eval_matches, 0
        if a.match:
            for _ in range(mwN):
                if a.model == "b":
                    _, mw, _, rnds = play_match_B(model, device, 0.0,
                                                  rule_seats={1: 1, 2: 1, 3: 1},
                                                  target=a.target)
                else:
                    _, mw, _, rnds = play_match(model, device, 0.0, rule_seats={1: 1, 2: 1, 3: 1},
                                                target=a.target)
                mdeals += rnds
                if mw == 0:
                    mw0 += 1
            print(f"[r{rnd}] eval match-vs-rule1: {mw0}/{mwN} (fair 0.25, {mdeals} deals)")
        ck = f"{a.out}.r{rnd}.pt"
        torch.save(model.state_dict(), ck)
        deal_eval = (w0 / N) if a.model != "b" else None
        with open(ck + ".json", "w") as f:
            json.dump({"games": total_games, "round": rnd, "eval_vs_rule1": deal_eval,
                       "eval_match_vs_rule1": mw0 / mwN if a.match else None,
                       "git": RunLogger.gitrev()}, f)
        log.log(event="eval", round=rnd, wins_vs_rule1=w0 if a.model != "b" else None,
                n=(N if a.model != "b" else None),
                match_wins_vs_rule1=mw0 if a.match else None, match_n=mwN if a.match else None,
                ckpt=ck)
        log.log(event="checkpoint", round=rnd, path=ck, games=total_games)
        # Decay exploration across rounds.
        eps_now = max(0.02, a.eps * (0.8 ** (rnd + 1)))
    torch.save(model.state_dict(), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
