#!/usr/bin/env bash
#BSUB -q gpuv100
#BSUB -J transformer-test
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 0:30
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/generate_transformer_%J.out
#BSUB -e hpc/logs/generate_transformer_%J.err

# Submit from the repository root with: bsub < hpc/run_generate_transformer.sh

set -euo pipefail
cd /work3/s203530/02456-autoregressive-project
source hpc/env.sh

uv run python src/generate/generate_transformer.py
