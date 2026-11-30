#!/bin/bash
# 34zR3: three-state single-forward isolation, same machine, sequential runs.
# States differ ONLY by env (same binary, same pack, same seeds):
#   legacy   - neither toggle
#   stream   - VRAM_LAYER_STREAM=1   (G19 Phase 2 ring upload pipeline)
#   stm_i32  - streaming + VRAM_LOGITS_I32=1 (G19.5 Option A i32 logits store)
# Each state: 8 injected verify jobs (one forward_unit each), the miner's own
# log line carries the forward wall time; replies captured for the bit-exact
# cross-state diff. Graceful exit after all replies (the miner's stop path).
# Pre: miner built (--features cuda); pack p0-8b-n388; gate_harness.py beside.
set -u
BIN=${1:?usage: drive_r3.sh <miner-binary> <pack-dir> <out-dir>}
PACK=${2:?pack dir}
OUT=${3:-r3out}
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
{
  echo "binary sha256: $(sha256sum "$BIN" | cut -c1-16)"
  echo "pack SHA256SUMS head: $(head -1 "$PACK/SHA256SUMS" 2>/dev/null)"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l
} > "$OUT/env.txt"

run_state() {
  local name=$1; shift
  n_pre=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  echo "[$name] start $(date -Is) (pre compute-apps=$n_pre)"
  env "$@" python3 "$HERE/gate_harness.py" --exe "$BIN" --pack "$PACK" \
      --jobs 8 --no-stop --label "r3-$name" \
      --save-replies "$OUT/replies-$name.jsonl" \
      > "$OUT/stdout-$name.txt" 2>&1
  echo "[$name] done $(date -Is) rc=$?"
}

run_state legacy
run_state stream  VRAM_LAYER_STREAM=1
run_state stm_i32 VRAM_LAYER_STREAM=1 VRAM_LOGITS_I32=1
python3 -I "$HERE/summarize_r3.py" "$OUT"
