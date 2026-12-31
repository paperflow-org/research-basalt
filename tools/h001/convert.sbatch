#!/bin/bash
# CPU job: Basalt's Qwen4 pack from RadixArk's NVFP4 checkpoint (convert.py --checkpoint).
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 04:00:00
set -euo pipefail
source /scratch/$USER/research-basalt/h001/code/run.sh
B=$W/basalt/v0.12.0; mkdir -p $W/models/q4-basalt
apptainer exec --cleanenv --home $W/basalt -B $W --pwd $B $SIF/sglang.sif python3 tools/convert/convert.py \
  --checkpoint $W/models/q4 --out $W/models/q4-basalt/Qwen4-35B-A3B-NVFP4.basalt
ls -l $W/models/q4-basalt; sha256sum $W/models/q4-basalt/*.basalt
