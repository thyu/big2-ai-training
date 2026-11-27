#!/bin/bash
# usage: round_p.sh <N> <warm_suffix> -- trains a/b/c/d, verifies, one FFA.
# Two waves (GPU memory): wave1 = A+B+C concurrent, wave2 = D alone.
# Fails LOUD (nonzero exit) if any checkpoint missing. Trainers exit(1) on
# missing warm-state: never silent from-scratch.
# Models live OUTSIDE the repo: $BIG2_MODELS_DIR (default ~/workspace/big2-models).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODELS="${BIG2_MODELS_DIR:-$HOME/workspace/big2-models}"
mkdir -p "$MODELS"
cd "$(dirname "$0")/../trainers"
PY=../.venv/bin/python
N=$1; W=$2
[ -z "$N" ] && { echo "FATAL: round number required"; exit 1; }
echo "=== ROUND $N (warm=$W) MODELS=$MODELS START ==="
for M in a b c d; do
  [ -f "$MODELS/${M}_${W}.pt" ] || { echo "FATAL: missing warm $MODELS/${M}_${W}.pt"; exit 1; }
done
LRA=$($PY -c "print(1e-3 * 0.9**($N-1))")
LRT=$($PY -c "print(3e-4 * 0.9**($N-1))")
EPS=$($PY -c "print(max(0.05, 0.15 * 0.95**($N-1)))")
echo "round $N LR: A=$LRA B/C/D=$LRT eps=$EPS"
$PY dmc.py --model a --match 1 --games 300 --epochs 5 --lr $LRA --eps $EPS --warm-state "$MODELS/a_$W.pt" --out "$MODELS/a_r$N.pt" > "$MODELS/r$N-a.log" 2>&1 &
$PY league.py --model b --match 1 --games 300 --epochs 5 --lr $LRT --eps $EPS --warm-state "$MODELS/b_$W.pt" --out "$MODELS/b_r$N.pt" > "$MODELS/r$N-b.log" 2>&1 &
$PY league.py --model c --match 1 --games 300 --epochs 5 --lr $LRT --eps $EPS --warm-state "$MODELS/c_$W.pt" --out "$MODELS/c_r$N.pt" > "$MODELS/r$N-c.log" 2>&1 &
wait
for M in a b c; do
  [ -f "$MODELS/${M}_r$N.pt" ] || { echo "FATAL: wave1 missing $MODELS/${M}_r$N.pt"; exit 1; }
done
$PY league.py --model d --match 1 --games 300 --epochs 5 --batch 512 --lr $LRT --eps $EPS --warm-state "$MODELS/d_$W.pt" --out "$MODELS/d_r$N.pt" > "$MODELS/r$N-d.log" 2>&1
[ -f "$MODELS/d_r$N.pt" ] || { echo "FATAL: wave2 missing $MODELS/d_r$N.pt"; exit 1; }
echo "=== R$N TRAIN DONE ==="
$PY polyak_gate.py --n $N --warm $W --dir "$MODELS" 2>&1 || { echo "FATAL: polyak_gate failed"; exit 1; }
for M in a b c d; do
  if ! $PY deal_duel.py --arch $M --new "$MODELS/${M}_r$N.pt" --old "$MODELS/${M}_$W.pt" --deals 100 2>&1; then
    echo "DUEL-GATE: $M reverted to $W"
    cp "$MODELS/${M}_$W.pt" "$MODELS/${M}_r$N.pt"
  fi
done
$PY xplay4.py --a "$MODELS/a_r$N.pt" --b "$MODELS/b_r$N.pt" --c "$MODELS/c_r$N.pt" --d "$MODELS/d_r$N.pt" --matches 200 --pass-cand 1 2>&1
echo "=== R$N FFA-POST DONE ==="
$PY ../ops/avg_table.py --dir "$MODELS" $N 2>&1
$PY deal_eval.py --a "$MODELS/a_r$N.pt" --b "$MODELS/b_r$N.pt" --c "$MODELS/c_r$N.pt" --d "$MODELS/d_r$N.pt" --deals 200 --pass-cand 1 2>&1
echo "=== R$N LEAGUE-DEALS DONE ==="
