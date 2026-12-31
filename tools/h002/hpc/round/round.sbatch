#!/bin/bash
# Copied from research-inference-engines (tools/hpc/round, commit 467065b) for H-002: RTX PRO 6000, weights,
# images and inputs read from that study's scratch folder ($SOURCE, bound read-only), results in $WORK.
# SMOKE=1 runs every configuration once on a few inputs and keeps its results apart from the rounds.
# GPU job: one round of one workload (rules/measurement.yaml, definition l40s_repeat): every program at its default
# and its tuned configuration, in the order of plan.tsv, each in a fresh process. Run from tools/hpc/round with
# WORK, LOAD and ROUND set. A round that does not fit is continued by submitting the job again on the same node.
# Optional: CODE (commit of these scripts). Results: $WORK/rounds/results/<workload>__r<N>__<engine>__<config>.*
#SBATCH -p sharing
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --exclude=d4075,d4078  # CUDA does not start there (cuInit 999, 2026-12-31)
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:59:00
set -uo pipefail
: "${WORK:?}" "${LOAD:?}" "${ROUND:?}" "${SOURCE:?}"
SMOKE=${SMOKE:-}
export PYTHONDONTWRITEBYTECODE=1
CODE=${CODE:-unknown}
WALL=3540 LIMIT=2400 SCORING=240
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
module load python/3.13.5
# CHAIN is a list of workloads: one job after another takes the first round of them with runs left.
submit_next() {  # workload round try [sbatch options] -> the job that goes on
  [ -e "$WORK/STOP" ] && { echo "STOP file, no further job"; return 0; }
  local l=$1 r=$2 t=$3; shift 3
  for i in $(seq 20); do
    sbatch "$@" -J "h002-${SMOKE:+smoke-}$l" -o "$WORK/logs/%x-%j.log" --export=ALL,LOAD="$l",ROUND="$r",TRY="$t" round.sbatch && return 0
    sleep 30
  done
  return 1
}
next_round() {
  local l r n rounds=5 row
  [ -z "$SMOKE" ] || rounds=1
  for r in $(seq $rounds); do
    for l in ${CHAIN:-}; do
      while IFS=$'\t' read -r _ _ engine config _; do
        if [ ! -s "$T/results/${l}__r${r}__${engine}__${config}.json" ]; then
          [ -e "$T/claims/${l}__r$r" ] && break
          submit_next "$l" "$r" 0; return
        fi
      done < <(awk -F'\t' -v l="$l" -v r="$r" '$1 == l && $2 == r' plan.tsv)
    done
  done
  # a smoke run in which every configuration gave a result goes on to the rounds by itself; any failure waits
  # for a person to read it first
  if [ -n "$SMOKE" ] && (( $(ls "$T"/results/*__r1__*.score.json 2>/dev/null | wc -l) == $(awk -F'\t' '$2 == 1' plan.tsv | wc -l) )); then
    echo "smoke run complete, starting the rounds"; SMOKE= submit_next text 1 0; return
  fi
  echo "chain done"
}
# every input is handed over at once, and a server takes one connection for each
ulimit -n "$(ulimit -Hn)"
TRIAL_DIR=$(cd ../trial && pwd) CODE_DIR=$(cd .. && pwd)
INPUT=measured; T="$WORK/rounds"
[ -z "$SMOKE" ] || { INPUT=smoke; T="$WORK/smoke"; }
R="$T/results"; INPUT_SET="$WORK/inputs/$INPUT"
key="${LOAD}__r$ROUND"
mkdir -p "$R" "$T/versions" "$T/nodes" "$T/claims"
# the few inputs of a smoke run are cut here, on a compute node
if [ -n "$SMOKE" ]; then
  mkdir -p "$INPUT_SET"
  python3 - "$SOURCE/inputs/tuning" "$INPUT_SET" "$LOAD" <<'PY'
import json, shutil, sys
from pathlib import Path
src, out, w = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
(out / f"{w}.json").write_text(json.dumps(json.loads((src / f"{w}.json").read_text())[:8 if w == "image" else 16]))
shutil.copyfile(src / f"{w}-warmup.json", out / f"{w}-warmup.json")
if w == "asr":
    shutil.copyfile(src / "asr.npz", out / "asr.npz")
PY
fi

UUID=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES=$UUID
GPU=$(nvidia-smi -i "$UUID" --query-gpu=name --format=csv,noheader)
[[ "$GPU" == *"RTX PRO 6000 Blackwell"* ]] || { echo "wrong GPU: $GPU"; TRY=$(( ${TRY:-0} + 1 )); (( TRY < 5 )) && submit_next "$LOAD" "$ROUND" "$TRY" --exclude="d4075,d4078,$(hostname)"; exit 1; }
# a card that nvidia-smi lists but CUDA cannot use must not count as a program failing
cuda_ok() { timeout 300 "$WORK/venvs/diffusers/bin/python" -c 'import torch; assert (torch.ones(8, device="cuda") * 2).sum().item() == 16'; }
cuda_ok || { echo "CUDA does not work on $(hostname)"; TRY=$(( ${TRY:-0} + 1 )); (( TRY < 5 )) && submit_next "$LOAD" "$ROUND" "$TRY" --exclude="d4075,d4078,$(hostname)"; exit 1; }
used=$(nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits)
export DRIVER=$(nvidia-smi -i "$UUID" --query-gpu=driver_version --format=csv,noheader)
echo "node $(hostname) job $SLURM_JOB_ID $key gpu_used_MiB $used gpu \"$GPU\" driver $DRIVER open_files $(ulimit -n)"
(( used < 1000 )) || { echo "the card is not free, leaving the round to another job"; TRY=$(( ${TRY:-0} + 1 )); (( TRY < 5 )) && submit_next "$LOAD" "$ROUND" "$TRY" --exclude="d4075,d4078,$(hostname)"; exit 1; }
(( ${DRIVER%%.*} >= 580 )) || { echo "the driver is too old for the programs, leaving the round to another job"; TRY=$(( ${TRY:-0} + 1 )); (( TRY < 5 )) && submit_next "$LOAD" "$ROUND" "$TRY" --exclude="d4075,d4078,$(hostname)"; exit 1; }
node=$(cat "$T/nodes/$key" 2>/dev/null)
[ -z "$node" ] || [ "$node" = "$(hostname)" ] || { echo "$key runs on $node, not here"; exit 1; }
if ! mkdir "$T/claims/$key" 2>/dev/null; then
  owner=$(cat "$T/claims/$key/owner" 2>/dev/null)
  [ -n "$owner" ] && [ "$owner" != "$SLURM_JOB_ID" ] && [ -n "$(squeue -h -j "$owner" -t RUNNING -o %i 2>/dev/null)" ] \
    && { echo "job $owner is running $key"; exit 1; }
fi
echo "$SLURM_JOB_ID" > "$T/claims/$key/owner"
overlay="/tmp/$USER-max-$SLURM_JOB_ID"
trap 'chmod -R u+rwX "$overlay" 2>/dev/null; rm -rf "$overlay"' EXIT
source "$TRIAL_DIR/launch.sh"

# plan.tsv: workload, round, engine, config, seconds it needs, the tuning trial of the configuration, settings
mapfile -t rows < <(awk -F'\t' -v l="$LOAD" -v r="$ROUND" '$1 == l && $2 == r' plan.tsv)
ran=0 order=0
for row in "${rows[@]}"; do
  order=$((order + 1))
  IFS=$'\t' read -r load round engine config need trial settings <<< "$row"
  id="${key}__${engine}__${config}"
  res="$R/$id.json"; log="$R/$id.log"; mem="$R/$id.mem"
  [ -s "$res" ] && continue
  # the order is part of the round, so nothing is skipped ahead: the next job takes it up from here
  [ -z "$SMOKE" ] || need=60
  left=$(( WALL - SECONDS - SCORING ))
  (( left < need )) && break
  limit=$(( left < LIMIT ? left : LIMIT ))
  echo "$(hostname)" > "$T/nodes/$key"
  versions "$engine"
  trial_cmd "$engine" "$load" "$settings" "$res"
  nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$mem" & sampler=$!
  start=$(date +%s)
  timeout -k 20 "$limit" "${cmd[@]}" > "$log" 2>&1 < /dev/null; rc=$?
  took=$(( $(date +%s) - start ))
  kill $sampler; wait $sampler 2>/dev/null
  for p in $(nvidia-smi -i "$UUID" --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
  sleep 5
  timedout=$(( (rc == 124 || rc == 137) && took >= limit ))
  if [ ! -s "$res" ] && (( timedout && limit < LIMIT )); then
    echo "== $id cut by the end of the job after ${took}s, not counted"; break
  fi
  if grep -q '^FATAL:' "$log"; then
    echo "== $id container did not start, not counted: $(grep -m1 '^FATAL:' "$log" | cut -c1-200)"; rm -f "$res"; break
  fi
  if [ ! -s "$res" ]; then
    why="no result, exit $rc"; (( timedout )) && why="time limit of ${LIMIT}s"
    echo "{\"ok\": false, \"error\": \"$why\"}" > "$res"
  fi
  if grep -q '"ok": false' "$res" 2>/dev/null || [ ! -s "$res" ]; then
    cuda_ok || { echo "== $id not counted: CUDA stopped working on $(hostname)"; rm -f "$res"; break; }
  fi
  peak=$(sort -n "$mem" | tail -1)
  EXTRA="{\"round\": $round, \"config\": \"$config\", \"order\": $order}" \
    python3 "$CODE_DIR/tune/record.py" "$res" "$engine" "$load" "$trial" "$settings" "$took" "${peak:-0}" "$SLURM_JOB_ID" "$(hostname)" "$CODE" "$T/versions/$engine.txt"
  ran=$((ran + 1))
done

(source "$WORK/venvs/diffusers/bin/activate"; HF_HUB_OFFLINE=1 timeout -k 20 $(( WALL - SECONDS > 60 ? WALL - SECONDS : 60 )) python "$CODE_DIR/tune/score.py" "$WORK" "$INPUT" "$R")

open=0
for row in "${rows[@]}"; do
  IFS=$'\t' read -r load round engine config need trial settings <<< "$row"
  [ -s "$R/${key}__${engine}__${config}.json" ] || open=$((open + 1))
done
echo "ran $ran, open $open, $(date -Is)"
# what did not fit goes into another job on the same node; a finished round hands over to the next one of CHAIN
if (( open > 0 )); then
  (( ran > 0 )) && TRY=0 || TRY=$(( ${TRY:-0} + 1 ))
  (( TRY < 3 )) && submit_next "$LOAD" "$ROUND" "$TRY" -w "$(hostname)" || echo "chain stops at $key"
else
  next_round
fi
