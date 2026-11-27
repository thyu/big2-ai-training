#!/bin/bash
# Build the big2env pybind11 bridge against the GAME repo's engine sources.
# Usage: BIG2_GAME_DIR=~/workspace/code/big2 ./tools/build_env.sh
# Requires: uv venv with torch + pybind11 (see README).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GAME="${BIG2_GAME_DIR:-$HOME/workspace/code/big2}"
if [ ! -f "$GAME/big2_cpp/src/poker_engine.cpp" ]; then
  echo "FATAL: game engine not found at $GAME (set BIG2_GAME_DIR)"
  exit 1
fi
PY="$ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "FATAL: no venv at $ROOT/.venv (see README: uv venv + uv pip install)"
  exit 1
fi
EXT=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
g++ -O2 -shared -std=c++17 -fPIC $($PY -m pybind11 --includes) \
  -I"$GAME/big2_cpp/include" -I"$GAME/big2_cpp/src" \
  "$GAME/big2_cpp/src/poker_engine.cpp" \
  "$GAME/big2_cpp/src/nn_value.cpp" \
  "$ROOT/bridge/big2env.cpp" \
  -o "$ROOT/trainers/big2env$EXT"
echo "built $ROOT/trainers/big2env$EXT"
