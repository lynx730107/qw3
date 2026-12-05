#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

if [ ! -x ./qw3-server ]; then
    make -j4 qw3-server
fi

MODEL="$root/../../models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
# Two slots (--ctx 32768 + --aux-ctx 4096 = ~848 MiB KV+DeltaNet) + ~400 MiB
# prefill scratch: default 3 CPU-MoE layers (~16.08 GiB GPU weights) keeps
# plenty of headroom inside 17.76 GiB working set with zero OOM/swap.
# Override with QW3_Q4_CPU_MOE_LAYERS=2 if running single-slot (--aux-ctx 0).
export QW3_Q4_CPU_MOE_LAYERS="${QW3_Q4_CPU_MOE_LAYERS:-3}"
exec ./qw3-server --metal --kv-f16 --ctx 32768 --aux-ctx 4096 --port 8080 \
    -m "$MODEL" "$@"
