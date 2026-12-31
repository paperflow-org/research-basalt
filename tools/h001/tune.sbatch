#!/bin/bash
# GPU job: tuning trials of plan.tsv in order, one process each, until the job's time is used up; then it
# submits itself again. Stop the chain with: touch $W/STOP. A trial gets trial_time_limit (1800 s); one cut
# by the end of the job is not counted and is run again by the next job.
#SBATCH -p sharing
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 00:59:00
#SBATCH --exclude=d4075,d4078  # cuInit returns 999 there (jobs 13168957, 13169897)
set -uo pipefail
source /scratch/$USER/research-basalt/h001/code/run.sh
WALL=3540 LIMIT=1800 SPARE=150
gpu_check
R=$W/tune; mkdir -p $R
[ -e $W/STOP ] && { echo stopped; exit 0; }
basalt_tree || exit 1
stage_images || exit 1
score() { apptainer exec --cleanenv --home $L -B $W --pwd $W/code $SIF/sglang.sif python3 score.py "$@"; }
ran=0 done_now=0
while IFS=$'\t' read -r model load engine n settings; do
  id=${model}__${load}__${engine}__$n res=$R/${model}__${load}__${engine}__$n.json
  [ -s "$res" ] && continue
  [ -e $W/STOP ] && break
  stage_model $engine $model || break
  left=$(( WALL - SECONDS - SPARE )); (( left < 420 )) && break
  limit=$(( left < LIMIT ? left : LIMIT ))
  echo "== $id $settings $(date +%T) limit $limit"
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $L/mem & sampler=$!
  start=$(date +%s)
  WARMUP=16 SETTINGS=$settings timeout -k 20 $limit bash -c "$(declare -f trial); W=$W SIF=$SIF L=$L; trial $engine $model $load $W/inputs/tuning-$load.json $res" > $L/log 2>&1 < /dev/null
  rc=$? took=$(( $(date +%s) - start ))
  kill $sampler; wait $sampler 2>/dev/null
  for p in $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader); do kill -9 $p 2>/dev/null; done
  sleep 5
  cp $L/log $R/$id.log; cp $L/mem $R/$id.mem
  if [ ! -s $res ]; then
    if (( (rc == 124 || rc == 137) && limit < LIMIT )); then echo "cut by the end of the job, not counted"; break; fi
    if grep -q '^FATAL:' $R/$id.log; then echo "container did not start, not counted"; break; fi
    echo "{\"ok\": false, \"error\": \"exit $rc after ${took}s (limit $limit s)\"}" > $res
  else
    score $res $W/inputs/tuning-$load.json $W/models/$model
  fi
  peak=$(sort -n $R/$id.mem | tail -1)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$SLURM_JOB_ID" "$(hostname)" "$start" "$took" "${peak:-0}" >> $R/runs.tsv
  done_now=$(( done_now + 1 ))
done < $W/code/plan.tsv
total=$(wc -l < $W/code/plan.tsv) have=$(ls $R/*__*.json 2>/dev/null | wc -l)
echo "tuning $have/$total, this job $done_now"
# go on only while trials finish, so a broken setup cannot resubmit forever
if (( have < total && done_now > 0 )) && [ ! -e $W/STOP ]; then
  resubmit -o $W/logs/tune-%j.log $W/code/tune.sbatch
elif (( have == total )) && [ ! -e $W/STOP ]; then
  resubmit -o $W/logs/round-%j.log $W/code/round.sbatch  # tuning is complete: on to the timed rounds
fi
