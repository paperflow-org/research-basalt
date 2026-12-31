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
# the release archive has no tools/convert; take it from the source at the release's commit
mkdir -p $L/src && curl -fsSL https://github.com/jesdga95/basalt/archive/09a63c28966a905ba28752d74fd99a7ce970c961.tar.gz \
  | tar -xzf - -C $L/src --strip-components=1
apptainer exec --cleanenv --home $L -B $W -B $L --pwd $L/src $SIF/sglang.sif $B/.venv/bin/python tools/convert/convert.py \
  --checkpoint $W/models/q4 --out $W/models/q4-basalt/Qwen4-35B-A3B-NVFP4.basalt
ls -l $W/models/q4-basalt; sha256sum $W/models/q4-basalt/*.basalt
