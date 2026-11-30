#!/usr/bin/env bash
#BSUB -q gpuv100
#BSUB -J eval-mlp
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 4:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval_mlp%J.out
#BSUB -e hpc/logs/eval_mlp%J.err

set -euo pipefail

cd /dtu/blackhole/09/169225/02456-autoregressive-project

bash hpc/run_eval.sh \
    results/sequences/mlp_sequences.csv \
    results/eval/mlp