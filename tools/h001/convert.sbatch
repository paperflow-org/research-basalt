#!/bin/bash
# CPU job: Basalt's Qwen4 pack from RadixArk's NVFP4 checkpoint (convert.py --checkpoint).
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 04:00:00
set -euo pipefail
source /scratch/$USER/research-basalt/h001/code/run.sh
basalt_tree
B=$L/basalt; mkdir -p $W/models/q4-basalt
apptainer exec --cleanenv --home $L -B $W -B $L --pwd $B $SIF/sglang.sif .venv/bin/python tools/convert/convert.py \
  --checkpoint $W/models/q4 --out $W/models/q4-basalt/Qwen4-35B-A3B-NVFP4.basalt
ls -l $W/models/q4-basalt; sha256sum $W/models/q4-basalt/*.basalt
