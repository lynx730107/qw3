#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

if [ ! -x ./qw3-agent ]; then
    make -j4 qw3-agent
fi

# --kv-q8 halves GQA KV RAM (~1.33 GiB at 128k ctx + 60 MiB DeltaNet + 160 MiB
# QSA k_pool) and works with QSA sparse attention (top-2048 budget beyond 2051).
# Shard 2 (10.73 GiB Engram/PLE table) streams directly from SSD via F_NOCACHE
# + pread() through a bounded 216 MiB row cache (override via QW3_PLE_CACHE_MB;
# set QW3_PLE_CACHE_MB=0 for legacy mmap).
# Default 4 CPU-MoE layers (~15.68 GiB GPU weights) keeps 128k comfortably
# inside the 17.76 GiB M5 working set (~29 tok/s). For 256k (--ctx 262144),
# set QW3_Q4_CPU_MOE_LAYERS=8; for 64k (--ctx 65536), QW3_Q4_CPU_MOE_LAYERS=3.
# Override defaults via "$@", e.g. --nothink, --think-effort 0.2 (low) /
# 0.9 (xhigh), --think-budget 512, --kv-f16, --ctx 65536, --temp 0.7, or --cpu.
export QW3_Q4_CPU_MOE_LAYERS="${QW3_Q4_CPU_MOE_LAYERS:-4}"
exec ./qw3-agent --metal --kv-q8 --think-effort 0.2 --ctx 131072 \
    --temp 0.6 --top-p 0.95 --sample-top-k 20 --min-p 0 \
    -m "$root/../../models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" \
    --store-dir "$HOME/.qw3-agent-qwen4" "$@"
