#!/bin/bash
# Run on the cluster (control only): a work folder that reads the L40S study's images, weights, environments and
# inputs through links, without writing there.
set -euo pipefail
SOURCE=/scratch/$USER/research-inference-engines
BASE=/scratch/$USER/research-basalt/h002
W=$BASE/work
mkdir -p "$W/inputs" "$W/homes" "$W/logs"
for d in sif models venvs max-contrib; do ln -sfn "$SOURCE/$d" "$W/$d"; done
ln -sfn "$SOURCE/inputs/measured" "$W/inputs/measured"
ls -l "$W" "$W/inputs"
