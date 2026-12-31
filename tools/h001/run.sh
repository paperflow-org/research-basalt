# Sourced by the job scripts: how a trial process is started. Basalt's release binary and SGLang run in
# SGLang's image (Ubuntu 24.04, glibc 2.39, CUDA 13 cuBLAS), vLLM in vLLM's.
W=/scratch/$USER/research-basalt/h001
SIF=/scratch/$USER/research-inference-engines/sif
gpu_check() {
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=uuid --format=csv,noheader)
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,driver_version,memory.used --format=csv,noheader | tee /dev/stderr \
    | grep -q 'RTX PRO 6000 Blackwell' || { echo "not an RTX PRO 6000 Blackwell"; exit 1; }
  export DRIVER=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=driver_version --format=csv,noheader)
}
trial() {  # engine model workload inputs result
  local sif=sglang; [ "$1" = vllm ] && sif=vllm
  mkdir -p "$W/homes/$1"
  apptainer exec --nv --cleanenv --home "$W/homes/$1" -B "$W" --pwd "$W/code" \
    --env "HF_HUB_OFFLINE=1,PYTHONNOUSERSITE=1,CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES,H001_WORK=$W,WARMUP=${WARMUP:-0}" \
    --env "SETTINGS=${SETTINGS:-}" "$SIF/$sif.sif" python3 trial.py "$@"
}
