#!/bin/bash
# CPU job: the input sets.
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
set -euo pipefail
W=/scratch/$USER/research-basalt/h001
# downloads and outputs on the node's disk; only the finished files go to scratch
L=/tmp/$USER-h001-$SLURM_JOB_ID; mkdir -p $L/inputs $W/inputs; trap 'rm -rf $L' EXIT
apptainer exec --cleanenv --home $L -B $W -B $L --pwd $W/code --env HF_HOME=$L/hf \
  /scratch/$USER/research-inference-engines/sif/sglang.sif python3 prepare.py $L/inputs $W/models/q38
cp $L/inputs/*.json $W/inputs/
cd $W/inputs && sha256sum *.json
