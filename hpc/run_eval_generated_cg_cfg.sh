#!/usr/bin/env bash
#BSUB -q gpuv100
#BSUB -J eval-generated-cg-cfg
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 0:30
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_generated_cg_cfg%J.out
#BSUB -e hpc/logs/eval_generated_cg_cfg%J.err

# Submit with: bsub < hpc/run_eval_generated_cg_cfg.sh

set -euo pipefail
cd /work3/s203530/02456-autoregressive-project
source hpc/env.sh

shopt -s nullglob
for input_dir in results/sequences/cfg_sequences results/sequences/classifier_sequences; do
    for csv in "$input_dir"/*.csv; do
        uv run python eval/evaluate_generated_cg_cfg.py --sequence-csv "$csv"
    done
done
