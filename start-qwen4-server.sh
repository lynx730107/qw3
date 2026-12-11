#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

if [ ! -x ./qw3-server ]; then
    make -j4 qw3-server
fi

MODEL="$root/../../models/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
# --kv-q8 halves GQA KV RAM (~1.33 GiB at 128k ctx + 60 MiB DeltaNet + 160 MiB
# QSA k_pool). Shard 2 (10.73 GiB Engram/PLE table) streams directly from SSD
# via F_NOCACHE + pread() through a bounded 216 MiB row cache (QW3_PLE_CACHE_MB).
# Default 4 CPU-MoE layers (~15.68 GiB GPU weights) keeps 128k inside the
# 17.76 GiB working set with zero swap. For 256k (--ctx 262144), set
# QW3_Q4_CPU_MOE_LAYERS=8; for 64k (--ctx 65536), QW3_Q4_CPU_MOE_LAYERS=3.
export QW3_Q4_CPU_MOE_LAYERS="${QW3_Q4_CPU_MOE_LAYERS:-4}"
exec ./qw3-server --metal --kv-q8 --ctx 131072 --aux-ctx 0 --port 8080 \
    --think-effort 0.2 --think-budget 1536 --max-tokens 18192 \
    -m "$MODEL" "$@"
