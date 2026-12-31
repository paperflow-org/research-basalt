#!/bin/bash
# CPU job: checkpoints, Basalt's pack and release archive at pinned revisions, and the server environment.
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 03:00:00
set -euo pipefail
W=/scratch/$USER/research-basalt/h001
E=/scratch/$USER/research-inference-engines
mkdir -p $W/models $W/basalt $W/logs; export HF_HOME=$W/hf
module load python/3.13.5
source $E/venvs/tools/bin/activate
get() { hf download "$1" --revision "$2" --local-dir "$W/models/$3" "${@:4}" > /dev/null; echo "got $1@$2"; }
get QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 d9354ceb3a72781fe3512805162b50d86e19e815 q38
get RadixArk/Qwen4-35B-A3B-NVFP4 b5e5f103d0413640b83981af5b9cb932fd0e6d53 q4
get jesdga/Qwen3.8-27B-Basalt 531b0d26ccfb8d144b46d81a4f6ed295e75098b9 q38-basalt Qwen3.8-27B-QUASAR-NVFP4.basalt
deactivate
cd $W/basalt
if [ ! -f v0.12.0/.complete ]; then
  u=https://github.com/jesdga95/basalt/releases/download/v0.12.0
  [ -s basalt-v0.12.0-linux-x64.tar.gz ] && [ -s release.json ] || { curl -fsSLO $u/basalt-v0.12.0-linux-x64.tar.gz; curl -fsSLO $u/release.json; }
  # unpacked on the node's own disk first: a partial tree must never pass for a release
  t=$(mktemp -d); tar -xzf basalt-v0.12.0-linux-x64.tar.gz -C $t --strip-components=1
  rm -rf v0.12.0; cp -a $t v0.12.0; rm -rf $t; touch v0.12.0/.complete
fi
sha256sum basalt-v0.12.0-linux-x64.tar.gz; grep -c . release.json
apptainer exec --cleanenv --home $W/basalt -B $W $E/sif/sglang.sif sh -c "cd $W/basalt/v0.12.0 && UV_PYTHON=/usr/local/bin/python3 UV_PYTHON_DOWNLOADS=never UV_CACHE_DIR=$W/basalt/uv-cache uv sync --locked && bin/basalt --version"
du -sh $W/models/*
