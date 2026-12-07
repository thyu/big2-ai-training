#!/bin/bash
# usage: round_d.sh <N> -- D-only league round (new era from R121).
# Phase A: 1000 matches @ target 25 (short-format volume).
# Phase B:  100 matches @ target 100 (long-format alignment).
# Then: polyak gate, duel gate vs warm start, duel3 eval vs rolling baseline.
# Fails LOUD on any gate failure. Checkpoints live in $BIG2_MODELS_DIR.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODELS="${BIG2_MODELS_DIR:-$HOME/workspace/big2-models}"
mkdir -p "$MODELS"
cd "$(dirname "$0")/../trainers"
PY=../.venv/bin/python
N=$1; W=r$((N-1))
[ -z "$N" ] || [ "$N" -lt 121 ] && { echo "FATAL: round_d.sh needs N >= 121"; exit 1; }
echo "=== ROUND $N (warm=$W) MODELS=$MODELS START ==="
[ -f "$MODELS/d_${W}.pt" ] || { echo "FATAL: missing warm $MODELS/d_${W}.pt"; exit 1; }
EPS=0.05
# Phase A: short-format volume (fresh-era LR).
$PY league.py --model d --match 1 --games 1000 --target 25 --epochs 5 --batch 512 \
  --lr 5e-5 --eps $EPS --warm-state "$MODELS/d_$W.pt" --out "$MODELS/d_r$N.tmp.pt" \
  > "$MODELS/r$N-dA.log" 2>&1 || { echo "FATAL: phase A failed"; exit 1; }
[ -f "$MODELS/d_r$N.tmp.pt" ] || { echo "FATAL: phase A produced no checkpoint"; exit 1; }
# Phase B: long-format alignment (smaller LR), warm-started from phase A.
$PY league.py --model d --match 1 --games 100 --target 100 --epochs 5 --batch 512 \
  --lr 2.5e-5 --eps $EPS --warm-state "$MODELS/d_r$N.tmp.pt" --out "$MODELS/d_r$N.pt" \
  > "$MODELS/r$N-d.log" 2>&1 || { echo "FATAL: phase B failed"; exit 1; }
[ -f "$MODELS/d_r$N.pt" ] || { echo "FATAL: phase B produced no checkpoint"; exit 1; }
rm -f "$MODELS/d_r$N.tmp.pt"
echo "=== R$N TRAIN DONE (1000x25 + 100x100) ==="
$PY polyak_gate.py --n $N --warm $W --dir "$MODELS" --models d 2>&1 || { echo "FATAL: polyak_gate failed"; exit 1; }
if ! $PY deal_duel.py --arch d --new "$MODELS/d_r$N.pt" --old "$MODELS/d_$W.pt" --deals 100 2>&1; then
  echo "DUEL-GATE: d reverted to $W"
  cp "$MODELS/d_$W.pt" "$MODELS/d_r$N.pt"
fi
# Rolling baseline: round((N-20)/10)*10, walk down by 10 until a file exists.
B=$(( ( (N - 20) / 10 ) * 10 ))
[ $(( (N - 20) % 10 )) -ge 5 ] && B=$(( B + 10 ))
while [ $B -gt 0 ] && [ ! -f "$MODELS/d_r$B.pt" ]; do B=$(( B - 10 )); done
[ -f "$MODELS/d_r$B.pt" ] || { echo "FATAL: no baseline checkpoint found"; exit 1; }
echo "=== R$N baseline: d_r$B.pt ==="
$PY duel3.py --new "$MODELS/d_r$N.pt" --base "$MODELS/d_r$B.pt" --matches 100 --target 100 --pass-cand 1 2>&1
echo "=== R$N DUEL3 DONE ==="
