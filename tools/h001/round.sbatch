#!/bin/bash
# GPU job: one round of one cell (rules/measurement.yaml, definition round): every program at its tuned
# configuration, each in a fresh process, in the round's order; then it submits itself again for the next one.
# The whole round runs in this one job. A round that the job's end cuts is thrown away and run again (twice at
# most, noted in rounds/<cell>__r<N>/cut). Stop the chain with: touch $W/STOP.
#SBATCH -p sharing
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 00:59:00
set -uo pipefail
source /scratch/$USER/research-basalt/h001/code/run.sh
WALL=3540 SPARE=150
gpu_check
[ -e $W/STOP ] && { echo stopped; exit 0; }
mkdir -p $W/homes/prepare $W/rounds
py() { apptainer exec --cleanenv --home $W/homes/prepare -B $W --pwd $W/code $SIF/sglang.sif python3 "$@"; }
py choose.py $W > /dev/null || exit 1
next=$(py rounds.py $W) || exit 1
[ -n "$next" ] || { echo "no round left"; exit 0; }
mapfile -t rows <<< "$next"
read -r model load number <<< "${rows[0]}"
R=$W/rounds/${model}__${load}__r$number
mkdir -p $R; rm -f $R/*.json $R/*.log $R/*.mem
order=0 cut=0
for row in "${rows[@]:1}"; do
  IFS=$'\t' read -r engine trial_number settings <<< "$row"
  order=$((order + 1)) res=$R/$engine.json
  left=$(( WALL - SECONDS - SPARE ))
  (( left < 60 )) && { cut=1; break; }
  echo "== $model $load round $number $engine trial $trial_number $settings $(date +%T) left $left"
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $R/$engine.mem & sampler=$!
  start=$(date +%s)
  WARMUP=16 SETTINGS=$settings timeout -k 20 $left bash -c "$(declare -f trial); W=$W SIF=$SIF; trial $engine $model $load $W/inputs/measured-$load.json $res" > $R/$engine.log 2>&1 < /dev/null
  rc=$? took=$(( $(date +%s) - start ))
  kill $sampler; wait $sampler 2>/dev/null
  for p in $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader); do kill -9 $p 2>/dev/null; done
  sleep 5
  if [ ! -s $res ]; then
    (( rc == 124 || rc == 137 )) && { cut=1; break; }
    grep -q '^FATAL:' $R/$engine.log && { echo "container did not start, round not counted"; exit 1; }
    echo "{\"ok\": false, \"error\": \"exit $rc after ${took}s\"}" > $res
  else
    py score.py $res $W/inputs/measured-$load.json $W/models/$model
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${model}__${load}__${engine}__r$number" "$SLURM_JOB_ID" "$(hostname)" "$start" "$took" \
    "$(sort -n $R/$engine.mem | tail -1)" "$order $trial_number $DRIVER" >> $W/rounds/runs.tsv
done
if (( cut )); then echo "$SLURM_JOB_ID" >> $R/cut; echo "round cut by the end of the job"
else echo "$SLURM_JOB_ID" > $R/done; fi
[ -e $W/STOP ] || sbatch -o $W/logs/round-%j.log $W/code/round.sbatch
