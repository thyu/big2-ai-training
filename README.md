# big2-ai-training — self-play training for the Big Two AI

Trains the Big Two playing policy (Models A/B/C/D) via Deep Monte-Carlo
self-play. This repo contains ONLY the training loop. The shipped game lives
in the separate `king-of-big-2` repo; the contract between them is the
quantized int8 weight headers (`weights_d{0..3}_q.hpp`), produced here and
compiled into the game binary there.

## Layout
- `trainers/` — DMC loop (`dmc.py`, `league.py`), model defs, collectors,
  cross-play evals (`xplay*.py`, `deal_eval.py`, `deal_duel.py`), training
  utils (`polyak_gate.py`, `sim_d.py`, calibration dumps).
- `bridge/` — `big2env.cpp`: pybind11 bridge compiling the game repo's
  engine (rules + legal-gen) with no game dependencies.
- `ops/` — league runner (`round_p.sh`), supervisor (`chain2.sh`),
  FFA table printer (`avg_table.py`). All write under `$BIG2_MODELS_DIR`.
- `models/` — local durable checkpoints (gitignored; default location is
  `~/workspace/big2-models`, shared for continuity).

## Setup
```sh
uv venv .venv
uv pip install --python .venv/bin/python pybind11 "numpy<2" torch \
  --index-url https://download.pytorch.org/whl/cu124
BIG2_GAME_DIR=~/workspace/code/big2 ./tools/build_env.sh
```
`BIG2_GAME_DIR` defaults to `~/workspace/code/big2` (sibling checkout).
`BIG2_MODELS_DIR` defaults to `~/workspace/big2-models` (durable
checkpoints live outside every repo; set it to override).
`./tools/build_env.sh` compiles `bridge/big2env.cpp` against the game
repo's engine headers into `trainers/big2env*.so` (rebuilt, never committed).

## Tools
- `tools/quantize_d.py` — PTQ export: fp32 `.pt` + calibration dump ->
  int8 header for the game binary (`--out $BIG2_MODELS_DIR/weights_d_q.hpp`).
- `ops/round_p.sh` — one league round (all four models, gated promotion,
  cross-play evals). `ops/chain2.sh` — guarded supervisor loop.
- `trainers/` scripts are single-purpose (collect/train/eval per round).

## Typical loop
```sh
# single round, 300 matches, model D from scratch:
./.venv/bin/python trainers/league.py --model d --match 1 --games 300 --rounds 1 \
  --warm-state "" --out $BIG2_MODELS_DIR/d_test.pt
# full league round (all four models) + cross-play eval:
./ops/round_p.sh 1 prep
```

## Promoting to the game
When a round checkpoint beats the bar, generate headers and hand them to
the game repo (which compiles them into the shipped binary):
```sh
./.venv/bin/python trainers/quantize_d.py --pt $BIG2_MODELS_DIR/<ckpt>.pt \
  --cal $BIG2_MODELS_DIR/<cal>.npz --out $BIG2_MODELS_DIR/weights_d_q.hpp [--ncal N]
# then: copy weights_d_q.hpp into the game repo (see its docs) and rebuild
```
The `.pt` checkpoints themselves never enter git (too large, rebuildable);
only the generated int8 headers ship with the game.

## Model lineage (frozen)
- A (92K MLP) / B (177K transformer) — baselines.
- C (~880K transformer + opponent typing) — spec only, never built.
- D (~904K = C + residual stream + rank bias + seat-aware tags + 2 aux heads)
  — the shipped architecture. See game repo journals 115-116 for the design.
- Round checkpoints (`d_rN.pt`) live under `$BIG2_MODELS_DIR`; the four
  deployed tiers are warm-started per the game repo's promotion notes.

## Full history
File history before the repo split lives in `king-of-big-2` git history
(design docs, journals, early trainers). This repo starts fresh at the
D-era training loop.
