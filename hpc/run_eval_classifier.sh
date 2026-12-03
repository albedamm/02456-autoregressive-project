#!/usr/bin/env bash
#BSUB -q gpuv100
#BSUB -J eval-classifier
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 4:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_classifier%J.out
#BSUB -e hpc/logs/eval_classifier%J.err

# RUn each classifier parameter set through hpc/run_eval.sh:
## Submit with: bsub < hpc/run_generate_classifier.sh

set -uo pipefail
cd /work3/s203530/02456-autoregressive-project

IN_DIR="results/sequences/classifier_sequences"
OUT_ROOT="results/eval/classifier_eval"
mkdir -p "$OUT_ROOT"

failed=()
shopt -s nullglob
for csv in "$IN_DIR"/*.csv; do
    name="$(basename "$csv" .csv)"
    out="$OUT_ROOT/$name"
    if [ -f "$out/summary.csv" ]; then
        echo "Skipping $name (already evaluated)."
        continue
    fi
    echo "Evaluating $name..."
    if ! bash hpc/run_eval.sh "$csv" "$out"; then
        echo "Evaluation failed for $name." >&2
        failed+=("$name")
    fi
done

if [ "${#failed[@]}" -gt 0 ]; then
    echo "These classifier sets could not be evaluated: ${failed[*]}" >&2
    exit 1
fi
echo "Finished evaluating all CSV files in $IN_DIR. Results are in $OUT_ROOT."
