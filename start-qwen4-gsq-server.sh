#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

if [ ! -x ./qw3-server ]; then
    make -j4 qw3-server
fi

MODEL="${MODEL:-$root/../../models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
# GSQ-RCO-IQ3_XXS (~13.06 GiB GPU weights) fits 40/40 MoE layers inside the
# 17.76 GiB M5 working set with 0 CPU-MoE layers and 0 swap at 128k (--kv-q8:
# ~1.36 GiB GQA KV + 60 MiB DeltaNet + 160 MiB QSA k_pool, ~3.2 GiB headroom).
# Shard 2 (Engram/PLE) streams from SSD via F_NOCACHE + pread() with a bounded
# 216 MiB row cache (QW3_PLE_CACHE_MB). For 256k (--ctx 262144), 0 CPU layers
# still fits (~15.8 GiB total); override via QW3_Q4_CPU_MOE_LAYERS if needed.
export QW3_Q4_CPU_MOE_LAYERS="${QW3_Q4_CPU_MOE_LAYERS:-0}"
exec ./qw3-server --metal --kv-q8 --ctx 131072 --aux-ctx 0 --port 8080 \
    --think-effort 0.2 --think-budget 1536 --max-tokens 18192 \
    -m "$MODEL" "$@"
