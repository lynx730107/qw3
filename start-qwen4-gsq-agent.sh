#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

if [ ! -x ./qw3-agent ]; then
    make -j4 qw3-agent
fi

MODEL="${MODEL:-$root/../../models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
# GSQ-RCO-IQ3_XXS (~13.06 GiB GPU weights) fits 40/40 MoE layers inside the
# 17.76 GiB M5 working set with 0 CPU-MoE layers and 0 swap at 128k (--kv-q8).
# Shard 2 (Engram/PLE) streams from SSD via F_NOCACHE + pread() with a bounded
# 216 MiB row cache (override via QW3_PLE_CACHE_MB; 0 for legacy mmap).
# Override defaults via "$@", e.g. --nothink, --think-effort 0.2 (low) /
# 0.9 (xhigh), --think-budget 1536, --kv-f16, --ctx 262144, --temp 0.7, or --cpu.
export QW3_Q4_CPU_MOE_LAYERS="${QW3_Q4_CPU_MOE_LAYERS:-0}"
exec ./qw3-agent --metal --kv-q8 --think-effort 0.2 --ctx 131072 \
    --temp 0.6 --top-p 0.95 --sample-top-k 20 --min-p 0 \
    -m "$MODEL" \
    --store-dir "$HOME/.qw3-agent-qwen4-gsq" "$@"
