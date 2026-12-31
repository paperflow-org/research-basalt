#!/bin/bash
# CPU job: the input sets.
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
set -euo pipefail
W=/scratch/$USER/research-basalt/h001
mkdir -p $W/inputs $W/homes/prepare
apptainer exec --cleanenv --home $W/homes/prepare -B $W --pwd $W/code --env HF_HOME=$W/hf \
  /scratch/$USER/research-inference-engines/sif/sglang.sif python3 prepare.py $W/inputs $W/models/q38
cd $W/inputs && sha256sum *.json
