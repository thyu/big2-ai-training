#!/bin/bash
# Guarded D-only league loop (new era from R121). Advances ONLY on verified
# round completion. Per-round proof = "DUEL3 DONE" in rN.log AND d_rN.pt on disk.
# Any failure -> halt loudly (no blind increment). Stop: touch $MODELS/STOP.
MODELS="${BIG2_MODELS_DIR:-$HOME/workspace/big2-models}"
OPS_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$MODELS"
cd "$MODELS"
log() { echo "[$(date -u +%H:%M)] $*"; }
N=122; PREV=r121
while [ ! -f STOP ]; do
  log "launching D-round R$N (warm=$PREV)"
  "$OPS_DIR/round_d.sh" $N > r$N.log 2>&1
  ok=1
  grep -q "DUEL3 DONE" r$N.log || ok=0
  [ -f d_r$N.pt ] || ok=0
  if [ $ok -eq 1 ]; then
    log "R$N VERIFIED complete"
    N=$((N+1)); PREV=r$((N-1))
  else
    log "FATAL: R$N failed verification, halting (not advancing)"
    exit 1
  fi
done
log "STOP file found, league halted cleanly."
