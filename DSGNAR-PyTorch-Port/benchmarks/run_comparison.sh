#!/usr/bin/env bash
# Head-to-head Burgers double-precision benchmark: this port vs the JAX
# reference, N seeds each, on one GPU. Run from the repository root:
#
#   benchmarks/run_comparison.sh [GPU_INDEX] [N_SEEDS] [OUT_DIR]
#
# The JAX runs need the reference repo's venv at jax-reference/.venv
# (see README). Results are written as JSON per run plus a summary table.
set -euo pipefail

GPU="${1:-0}"
N="${2:-3}"
OUT="${3:-benchmarks/results}"
mkdir -p "$OUT"

JAX_PY="jax-reference/.venv/bin/python"

for seed in $(seq 0 $((N - 1))); do
    echo "=== torch seed $seed ==="
    CUDA_VISIBLE_DEVICES=$GPU python3 examples/burgers_double_precision.py \
        --seed "$seed" --output "$OUT/torch_seed$seed.json" | tail -4

    if [ -x "$JAX_PY" ]; then
        echo "=== jax seed $seed ==="
        CUDA_VISIBLE_DEVICES=$GPU SEED=$seed OUT_JSON="$OUT/jax_seed$seed.json" \
            "$JAX_PY" benchmarks/jax_burgers_baseline.py | tail -2
    fi
done

python3 - "$OUT" <<'EOF'
import glob, json, sys
import numpy as np

out = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{out}/*_seed*.json")):
    d = json.load(open(f))
    rel = d["rel_l2"] if not isinstance(d["rel_l2"], dict) else d["rel_l2"]["u"]
    rows.append((f.split("/")[-1], len(d["loss_hist"]), rel, d["wall_time"]))
print(f"\n{'run':28s} {'steps':>6s} {'rel_l2':>10s} {'wall(s)':>8s}")
for name, steps, rel, wall in rows:
    print(f"{name:28s} {steps:6d} {rel:10.2e} {wall:8.1f}")
EOF
