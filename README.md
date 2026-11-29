# big2-ai-training — self-play league for the Big Two AI

Four neural networks (A, B, C, D) learn Big Two — the 4-player climbing card
game — by playing millions of matches against each other. No human data.
The strongest network, D, is the AI that ships in the game.

**Status:** league paused at R120 (chain halted cleanly; resume by clearing
the STOP file). D unbeaten throughout. Last verified FFA: R120 —
A=24 B=47 C=54 **D=75** (wins of 200).

## The models

| Model | Params | Idea in one line |
|---|---|---|
| A (QNet) | 114,514 | Card embeddings + MLP + LSTM memory. The baseline. |
| B (ModelB) | 177,122 | Small transformer (d=64). Beat A head-to-head, earned bigger budgets. |
| C (ModelC) | 886,402 | B grown up (d=128) + opponent typing. Ablation for D, trains every round. |
| **D (ModelD)** | **908,866** | **C + rank-bias tables + seat-aware history + 2 training-only aux heads. Ships in game.** |

All four share one contract: a 226-number view of the table in, one score
per legal move out (passing is scored as an explicit candidate).

![shared input/output](docs/arch_io.png)
![Model A](docs/arch_a.png)
![Model B](docs/arch_b.png)
![Model C](docs/arch_c.png)
![Model D](docs/arch_d.png)

Full architecture write-up with the verified per-round history:
[`docs/index.html`](docs/index.html).

## Repo map

| Dir | What lives here |
|---|---|
| `trainers/` | Models + self-play (`dmc.py`, `league.py`), evals (`xplay*.py`, `deal_eval.py`, `deal_duel.py`), gates (`polyak_gate.py`), calibration/parity dumps |
| `bridge/` | `big2env.cpp`: game rules compiled for Python (no game dependencies) |
| `ops/` | One round (`round_p.sh`), unattended chain (`chain2.sh`), FFA table printer |
| `tools/` | `quantize_d.py` (int8 export), `build_env.sh` (venv + bridge build) |
| `docs/` | This report + architecture diagrams |
| `models/` | Local pinned checkpoints only (gitignored). Durable home is `$BIG2_MODELS_DIR` (`~/workspace/big2-models`) — checkpoints never enter git |

## Run it

```sh
# one-time setup
uv venv .venv
uv pip install --python .venv/bin/python pybind11 "numpy<2" torch \
  --index-url https://download.pytorch.org/whl/cu124
BIG2_GAME_DIR=~/workspace/code/big2 ./tools/build_env.sh

# smoke test: 20 matches, model A from scratch
./.venv/bin/python trainers/dmc.py --model a --match 1 --games 20 \
  --out /tmp/a_smoke.pt

# one full league round (all 4 models, warm-started, gated, evaluated)
./ops/round_p.sh 121 r120

# unattended league (advances only on verified rounds, halts loudly on failure)
./ops/chain2.sh
```

## How one round works

1. **Train.** Each model plays 300 self-play matches (5 epochs). LR and
   exploration decay every round: LR = base × 0.9^(N−1) (1e-3 A, 3e-4 rest),
   eps = max(0.05, 0.15 × 0.95^(N−1)). Collection seed = round × 7919 + 13.
2. **Stability gate.** New weights blend with old (Polyak) and must beat
   their own previous version on fixed deals — else revert.
3. **Duel gate.** New vs old head-to-head; loser reverts.
4. **Cross-play.** Free-for-all, each seat a different model (200 matches),
   plus a league-deals table on fixed deals. Official score: 3-round FFA average.
5. **Promote or revert.** Any gate failure halts the chain loudly; nothing
   advances on an unverified round.

## Shipping to the game

The game never runs Python. Per tier: collect calibration states
(`trainers/dump_d_cal.py`), quantize (`tools/quantize_d.py --prefix D0..D3`),
parity-check the C++ forward against PyTorch
(`trainers/dump_parity.py` + game-side `parity_d`, gate: maxabs < 0.05),
then compile the headers into the game binary. Current tiers:
D0=d_r65 weak, D1=d_r75 normal, D2=d_r85 strong, D3=d_r95 strongest
(duel-verified ordering).

## Results

Through R120: D took the league lead at R15 and was never caught —
full trajectory in [`docs/index.html`](docs/index.html).
Latest: R118 A35 B44 C36 **D85**, R119 A47 B45 C44 **D64**, R120 A24 B47 C54 **D75**.
