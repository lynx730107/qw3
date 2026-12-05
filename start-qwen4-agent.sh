#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

if [ ! -x ./qw3-agent ]; then
    make -j4 qw3-agent
fi

# --kv-q8 halves GQA KV RAM (~680 MiB at 64k ctx + 60 MiB DeltaNet + 80 MiB QSA
# k_pool) and works with QSA sparse attention (top-2048 token budget beyond 2051).
# Shard 2 (10.73 GiB Engram/PLE table) stays CPU-only mmap automatically.
# Default 3 CPU-MoE layers (~16.08 GiB GPU weights) leaves safe headroom inside
# the 17.76 GiB working set at 64k ctx; override with QW3_Q4_CPU_MOE_LAYERS=2.
# Override defaults via "$@", e.g. --nothink, --think-effort 0.2 (low) /
# 0.9 (xhigh), --think-budget 512, --kv-f16, --ctx 32768, --temp 0.7, or --cpu.
export QW3_Q4_CPU_MOE_LAYERS="${QW3_Q4_CPU_MOE_LAYERS:-3}"
exec ./qw3-agent --metal --kv-q8 --ctx 65536 \
    --temp 0.6 --top-p 0.95 --sample-top-k 20 --min-p 0 \
    -m "$root/../../models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" \
    --store-dir "$HOME/.qw3-agent-qwen4" "$@"
