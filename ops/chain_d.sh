#!/bin/bash
# Guarded D-only league loop (new era from R121). Advances ONLY on verified
# round completion. Per-round proof = "DUEL3 DONE" in rN.log AND d_rN.pt on disk.
# Any failure -> halt loudly (no blind increment). Stop: touch $MODELS/STOP.
MODELS="${BIG2_MODELS_DIR:-$HOME/workspace/big2-models}"
OPS_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$MODELS"
cd "$MODELS"
log() { echo "[$(date -u +%H:%M)] $*"; }
# Resume-safe: pick up after the highest VERIFIED round (chain log first,
# checkpoint files as fallback). Unverified .pt files are re-run, never trusted.
N=$(grep -h -o "R[0-9]* VERIFIED complete" "$MODELS"/chain_d.log 2>/dev/null | grep -o "[0-9]*" | sort -n | tail -n 1)
if [ -z "$N" ]; then
  N=$(ls $MODELS/d_r*.pt 2>/dev/null | grep -o 'r[0-9]*' | grep -o '[0-9]*' | sort -n | tail -n 1)
fi
N=${N:-121}; N=$((N+1)); PREV=r$((N-1))
LIMIT=${ROUNDS:-0}
DONE_COUNT=0
while [ ! -f STOP ]; do
  log "launching D-round R$N (warm=$PREV)"
  "$OPS_DIR/round_d.sh" $N > r$N.log 2>&1
  ok=1
  grep -q "DUEL3 DONE" r$N.log || ok=0
  [ -f d_r$N.pt ] || ok=0
  if [ $ok -eq 1 ]; then
    log "R$N VERIFIED complete"
    DONE_COUNT=$((DONE_COUNT + 1))
    if [ "$LIMIT" -gt 0 ] && [ "$DONE_COUNT" -ge "$LIMIT" ]; then
      log "round limit reached ($LIMIT verified), halting cleanly."
      touch "$MODELS/STOP"
      exit 0
    fi
    N=$((N+1)); PREV=r$((N-1))
  else
    log "FATAL: R$N failed verification, halting (not advancing)"
    exit 1
  fi
done
log "STOP file found, league halted cleanly."
