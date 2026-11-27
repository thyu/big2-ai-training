#!/bin/bash
# Guarded open-ended league loop. Advances ONLY on verified round completion.
# Per-round proof = "LEAGUE-DEALS DONE" in rN.log AND all 4 checkpoints on disk.
# Any failure -> halt loudly (no blind increment). Stop: touch $MODELS/STOP.
MODELS="${BIG2_MODELS_DIR:-$HOME/workspace/big2-models}"
mkdir -p "$MODELS"
cd "$MODELS"
log() { echo "[$(date -u +%H:%M)] $*"; }
N=82; PREV=r81
while [ ! -f STOP ]; do
  log "launching R$N (warm=$PREV)"
  "$(dirname "$0")/round_p.sh" $N $PREV > r$N.log 2>&1
  ok=1
  grep -q "LEAGUE-DEALS DONE" r$N.log || ok=0
  for M in a b c d; do [ -f ${M}_r$N.pt ] || ok=0; done
  if [ $ok -eq 1 ]; then
    log "R$N VERIFIED complete"
    N=$((N+1)); PREV=r$((N-1))
  else
    log "FATAL: R$N failed verification, halting (not advancing)"
    exit 1
  fi
done
log "STOP file found, league halted cleanly."
