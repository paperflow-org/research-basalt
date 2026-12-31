# Sourced by the job scripts: how a trial process is started. Basalt's release binary and SGLang run in
# SGLang's image (Ubuntu 24.04, glibc 2.39, CUDA 13 cuBLAS), vLLM in vLLM's.
# Small files go to the node's own disk ($L, removed when the job ends): creating one on scratch can take
# many seconds, and a program that waits on such a write would be timed with it.
W=/scratch/$USER/research-basalt/h001
SIF=/scratch/$USER/research-inference-engines/sif
L=/tmp/$USER-h001-${SLURM_JOB_ID:-0}
mkdir -p "$L"
trap 'chmod -R u+rwX "$L" 2>/dev/null; rm -rf "$L"' EXIT
gpu_check() {
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=uuid --format=csv,noheader)
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,driver_version,memory.used --format=csv,noheader | tee /dev/stderr \
    | grep -q 'RTX PRO 6000 Blackwell' || { echo "not an RTX PRO 6000 Blackwell"; exit 1; }
  python3 -c 'import ctypes, sys; sys.exit(ctypes.CDLL("libcuda.so.1").cuInit(0))' \
    || { echo "CUDA does not start on $(hostname)"; exit 1; }
  export DRIVER=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=driver_version --format=csv,noheader)
}
basalt_tree() {  # unpack release v0.12.0 and its server environment into $L/basalt, once per job
  local B=$L/basalt
  [ -f "$B/.complete" ] && return
  mkdir -p "$B" && sha256sum "$W/basalt/basalt-v0.12.0-linux-x64.tar.gz" \
    && tar -xzf "$W/basalt/basalt-v0.12.0-linux-x64.tar.gz" -C "$B" --strip-components=1 \
    && apptainer exec --cleanenv --home "$L" -B "$L" --pwd "$B" "$SIF/sglang.sif" sh -c \
      "UV_PYTHON=/usr/bin/python3 UV_PYTHON_DOWNLOADS=never UV_CACHE_DIR=$L/uv uv sync --locked && bin/basalt --version" \
    && touch "$B/.complete" || { echo "FATAL: the Basalt release could not be set up"; return 1; }
}
stage() {  # copy one file or folder to the node's disk, once per job: scratch is far too slow to load from
  [ -e "$2.complete" ] && return
  mkdir -p "$(dirname "$2")" && rm -rf "$2" && cp -r "$1" "$2" && touch "$2.complete" \
    || { echo "FATAL: could not copy $1 to the node's disk"; return 1; }
}
stage_images() {  # both images; trials run from the copies
  stage "$SIF/sglang.sif" "$L/sif/sglang.sif" && stage "$SIF/vllm.sif" "$L/sif/vllm.sif" && SIF=$L/sif
}
stage_model() {  # engine model: the checkpoint, or for Basalt its pack
  local m=$2; [ "$1" = basalt ] && m=$2-basalt
  stage "$W/models/$m" "$L/models/$m"
}
resubmit() {  # sbatch arguments. The user's submit limit is shared with other work: wait for a place
  for i in {1..20}; do sbatch "$@" && return; sleep 30; done
  echo "could not submit: $*"; return 1
}
trial() {  # engine model workload inputs result
  local sif=sglang; [ "$1" = vllm ] && sif=vllm
  mkdir -p "$L/home/$1"
  apptainer exec --nv --cleanenv --home "$L/home/$1" -B "$W" -B "$L" --pwd "$W/code" \
    --env "HF_HUB_OFFLINE=1,PYTHONNOUSERSITE=1,CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES,H001_WORK=$W,H001_MODELS=$L/models,WARMUP=${WARMUP:-0}" \
    --env "BASALT_DIR=$L/basalt,SETTINGS=${SETTINGS:-}" "$SIF/$sif.sif" python3 trial.py "$@"
}
