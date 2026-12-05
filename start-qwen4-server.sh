#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

if [ ! -x ./qw3-server ]; then
    make -j4 qw3-server
fi

MODEL="$root/../../models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
# --kv-q8 halves GQA KV RAM (~680 MiB at 64k ctx + 60 MiB DeltaNet + 80 MiB QSA
# k_pool) + ~300 MiB prefill scratch: default 3 CPU-MoE layers (~16.08 GiB GPU
# weights) keeps plenty of headroom inside 17.76 GiB working set with zero swap.
# Override with QW3_Q4_CPU_MOE_LAYERS=2 or --aux-ctx 4096 as needed.
export QW3_Q4_CPU_MOE_LAYERS="${QW3_Q4_CPU_MOE_LAYERS:-3}"
exec ./qw3-server --metal --kv-q8 --ctx 65536 --aux-ctx 0 --port 8080 \
    -m "$MODEL" "$@"
