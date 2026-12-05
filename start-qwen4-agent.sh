#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

if [ ! -x ./qw3-agent ]; then
    make -j4 qw3-agent
fi

# --kv-f16 keeps 32k KV cache compact (~640 MiB GQA + 60 MiB DeltaNet) and
# works with QSA sparse attention (top-2048 token budget beyond 2051 tokens).
# Shard 2 (10.73 GiB Engram/PLE table) stays CPU-only mmap automatically.
# Override defaults via "$@", e.g. --nothink, --think-effort 0.2 (low) /
# 0.9 (xhigh), --think-budget 512, --ctx 65536, --temp 0.7, or --cpu.
exec ./qw3-agent --metal --kv-f16 --ctx 32768 \
    --temp 0.6 --top-p 0.95 --sample-top-k 20 --min-p 0 \
    -m "$root/../../models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" \
    --store-dir "$HOME/.qw3-agent-qwen4" "$@"
