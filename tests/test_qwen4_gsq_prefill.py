"""Compare GSQ Metal prefill paths on the same incremental prompt."""

import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get(
    "QW3_GSQ_MODEL",
    "../../models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
)
# Incremental batches include partial tiles, exact 128-token boundary (both N16
# and BF16 MPP active), and a transition to sparse attention.
FRONTIERS = (8, 25, 89, 217, 473, 985, 1497, 2521, 3417)
# In a 256-expert top-8 MoE, ~1e-3 MPP rounding can flip a borderline router slot
# (matching the existing Float MPP path on PLE/QSA/router). Bound drift so real
# numerical regressions fail while expected MoE routing variance passes.
MIN_BF16_TOP64_OVERLAP = 48
MAX_BF16_MEAN_DIFF = 1.0
MAX_BF16_MAX_DIFF = 3.0


def run(directory, *, n16, bf16):
    directory.mkdir()
    env = os.environ.copy()
    for key in ("QW3_Q4_MOE_MPP_DISABLE", "QW3_METAL_FLOAT_MPP_DISABLE",
                "QW3_Q4_MOE_N16_DISABLE", "QW3_Q4_BF16_MPP_DISABLE"):
        env.pop(key, None)
    if not n16:
        env["QW3_Q4_MOE_N16_DISABLE"] = "1"
    if not bf16:
        env["QW3_Q4_BF16_MPP_DISABLE"] = "1"
    env["QW3_Q4_CPU_MOE_LAYERS"] = "0"
    subprocess.run(
        ["./qw3-bench", "--metal", "-m", MODEL, "--prompt-file", "prompt_perf.txt",
         "--frontiers", ",".join(map(str, FRONTIERS)), "--gen-tokens", "0",
         "--dump-frontier-logits-dir", str(directory)],
        cwd=ROOT, env=env, check=True,
    )
    return [json.loads((directory / f"frontier_{n:06d}.top_logits.json").read_text())
            for n in FRONTIERS]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reference = run(root / "reference", n16=False, bf16=False)
        small = run(root / "small", n16=True, bf16=False)
        fast = run(root / "fast", n16=True, bf16=True)
        bf16_active = False
        for n, ref, tiled, actual in zip(FRONTIERS, reference, small, fast):
            batch = ref["prefill_tokens"]
            if batch >= 128:
                bf16_active = True
            assert ref["token_ids"] == tiled["token_ids"] == actual["token_ids"], n
            assert ref["top_logits"] == tiled["top_logits"], f"N16 mismatch at {n}"
            # MPP rounds BF16 projections differently from the FP32 row reduction.
            assert actual["argmax_id"] == ref["argmax_id"], f"argmax mismatch at {n}"
            scores = actual["top_logits"]
            assert len(scores) == 64 and all(math.isfinite(t["logit"]) for t in scores), n
            if not bf16_active:
                assert scores == ref["top_logits"], f"short prefill mismatch at {n}"
            else:
                ref_map = {t["id"]: t["logit"] for t in ref["top_logits"]}
                act_map = {t["id"]: t["logit"] for t in scores}
                common = ref_map.keys() & act_map.keys()
                diffs = [abs(act_map[tid] - ref_map[tid]) for tid in common]
                max_diff = max(diffs)
                mean_diff = sum(diffs) / len(diffs)
                top1_diff = abs(scores[0]["logit"] - ref["top_logits"][0]["logit"])
                print(
                    f"frontier={n:4d} batch={batch:4d} argmax={actual['argmax_id']:6d} "
                    f"common={len(common):2d}/64 top1_diff={top1_diff:.6f} "
                    f"mean_diff={mean_diff:.6f} max_diff={max_diff:.6f}"
                )
                assert len(common) >= MIN_BF16_TOP64_OVERLAP, (
                    f"low top-64 overlap at {n}: {len(common)}/64"
                )
                assert mean_diff <= MAX_BF16_MEAN_DIFF, (
                    f"BF16 MPP mean logit diff {mean_diff:.6f} > {MAX_BF16_MEAN_DIFF} at {n}"
                )
                assert max_diff <= MAX_BF16_MAX_DIFF, (
                    f"BF16 MPP max logit diff {max_diff:.6f} > {MAX_BF16_MAX_DIFF} at {n}"
                )


if __name__ == "__main__":
    main()
