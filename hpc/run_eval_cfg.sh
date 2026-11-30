#!/usr/bin/env bash
#BSUB -q gpuv100
#BSUB -J eval-cfg
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 4:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_cfg%J.out
#BSUB -e hpc/logs/eval_cfg%J.err

# Run each CFG parameter set through hpc/run_eval.sh:
# Submit from the repository root with: bsub < hpc/run_eval_cfg.sh

set -uo pipefail
cd /dtu/blackhole/09/169225/02456-autoregressive-project

IN_DIR="results/sequences/cfg_sequences"
OUT_ROOT="results/eval/cfg_eval"
mkdir -p "$OUT_ROOT"

failed=()
shopt -s nullglob
for csv in "$IN_DIR"/*.csv; do
    name="$(basename "$csv" .csv)"
    out="$OUT_ROOT/$name"
    if [ -f "$out/summary.csv" ]; then
        echo "Already done: $name, skipping"
        continue
    fi
    echo "===== $name"
    if ! bash hpc/run_eval.sh "$csv" "$out"; then
        echo "FAILED: $name" >&2
        failed+=("$name")
    fi
done

if [ "${#failed[@]}" -gt 0 ]; then
    echo "Failed sets: ${failed[*]}" >&2
    exit 1
fi
echo "All sets in $IN_DIR evaluated into $OUT_ROOT"