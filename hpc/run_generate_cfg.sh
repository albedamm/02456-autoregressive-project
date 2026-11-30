#!/usr/bin/env bash
#BSUB -q gpuv100
#BSUB -J generate-cfg
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 3:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/generate_cfg%J.out
#BSUB -e hpc/logs/generate_cfg%J.err

set -euo pipefail
cd /dtu/blackhole/09/169225/02456-autoregressive-project
source hpc/env.sh

uv run python src/generate/generate_cfg.py \
    --model-path trained_models/trained_cond_transformer_models/d384_h12_l4_lr0.001_drop0.2_labeldrop0.2_e60_s0.pth \
    --num-sequences 20 \
    --family AcyP HPr HU \
    --w 0 0.5 1 2 5 10 \
    --save-dir results/sequences/cfg_sequences \
    --seed 0