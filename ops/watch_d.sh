#!/bin/bash
# Hourly watchdog for the D-only league. Appends one status line per hour to
# $MODELS/hourly_status.log. Auto-restarts chain_d.sh ONLY on unexpected death
# (no STOP file, no FATAL halt, nothing running). Stands down on user STOP or
# gate failure (those need a human).
MODELS="${BIG2_MODELS_DIR:-$HOME/workspace/big2-models}"
LOG="$MODELS/hourly_status.log"
PIDF="$MODELS/watch_d.pid"
if [ -f "$PIDF" ] && ps -p "$(cat "$PIDF")" >/dev/null 2>&1; then
  echo "watchdog already running (pid $(cat "$PIDF"))"
  exit 0
fi
echo $$ > "$PIDF"
alive() { ps aux 2>/dev/null | grep -E "chain_d\.sh|round_d\.sh|league\.py|dmc\.py|duel3|deal_duel|polyak_gate" | grep -v grep | grep -v watch_d > /dev/null; }
while true; do
  ts=$(date -u +"%m-%d %H:%M")
  if [ -f "$MODELS/STOP" ]; then
    echo "[$ts] paused by user (STOP present), watchdog standing down" >> "$LOG"
    rm -f "$PIDF"
    exit 0
  fi
  cur=$(grep -h "launching D-round" "$MODELS"/chain_d.log 2>/dev/null | tail -n 1 | grep -o "R[0-9]*" | tail -n 1)
  last=$(grep -h "VERIFIED complete" "$MODELS"/chain_d.log 2>/dev/null | tail -n 1 | grep -o "R[0-9]*" | tail -n 1)
  if alive; then
    ffa=$(grep -h "DUEL3 over" "$MODELS"/r*.log 2>/dev/null | tail -n 1 | head -c 100)
    echo "[$ts] alive: training ${cur:-?}, last verified ${last:-?} | ${ffa:-no eval yet}" >> "$LOG"
  else
    if tail -n 5 "$MODELS"/chain_d.log 2>/dev/null | grep -q FATAL; then
      echo "[$ts] HALTED on gate failure (see chain_d.log) - needs human, standing down" >> "$LOG"
      rm -f "$PIDF"
      exit 0
    fi
    echo "[$ts] chain dead unexpectedly - restarting" >> "$LOG"
    nohup /home/thyu/workspace/big2-ai-training/ops/chain_d.sh > "$MODELS"/chain_d.log 2>&1 &
  fi
  sleep 3600
done
