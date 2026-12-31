#!/bin/bash
# GPU job: can each program load each checkpoint and answer a short, an image and a long prompt? PAIRS limits it.
#SBATCH -p sharing
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 00:59:00
#SBATCH --exclude=d4075,d4078  # cuInit returns 999 there (jobs 13168957, 13169897)
set -uo pipefail
source /scratch/$USER/research-basalt/h001/code/run.sh
gpu_check
stage_images || exit 1
R=$W/load; mkdir -p $R
apptainer exec --cleanenv --home $L -B $W $SIF/sglang.sif python3 - <<PY
import json
from PIL import Image, ImageDraw
im = Image.new("RGB", (448, 448), "white"); ImageDraw.Draw(im).rectangle((100, 100, 340, 340), fill="red"); im.save("$R/red.png")
json.dump([{"prompt": "What is 17 + 25? Answer with the number.", "image": None}], open("$R/short.json", "w"))
json.dump(json.load(open("$W/inputs/tuning-long.json"))[:1], open("$R/long.json", "w"))  # a full-length prompt, for the context limit
json.dump([{"prompt": "What colour is the square? One word.", "image": "$R/red.png"}], open("$R/vlm.json", "w"))
PY
for pair in ${PAIRS:-basalt:q38 vllm:q38 sglang:q38 vllm:q4 sglang:q4 basalt:q4}; do
  e=${pair%:*} m=${pair#*:}
  [ "$e" = basalt ] && { basalt_tree || continue; }
  stage_model $e $m || continue
  for load in short vlm long; do
    echo "=== $e $m $load $(date +%T)"
    if [ "$e" = basalt ] && ! ls $W/models/$m-basalt/*.basalt >/dev/null 2>&1; then echo "no pack"; continue; fi
    timeout -k 20 900 bash -c "$(declare -f trial); W=$W SIF=$SIF L=$L; trial $e $m $load $R/$load.json $R/$e-$m-$load.json" > $R/$e-$m-$load.log 2>&1
    echo "rc=$? $(head -c 300 $R/$e-$m-$load.json 2>/dev/null)"
    # a model that does not load for text is not tried for images
    grep -q '"ok": true' $R/$e-$m-$load.json 2>/dev/null || break
  done
done
# The whole load test passing (every program, checkpoint and workload; 17 + 25 read, the red square seen) is the
# smoke test that lets tuning start by itself. Anything less waits for a person to read the logs.
[ -z "${PAIRS:-}" ] || exit 0
python3 - $R <<'PY' || exit 0
import json, sys
bad = []
for e in ("basalt", "vllm", "sglang"):
    for m in ("q38", "q4"):
        for load, want in (("short", "42"), ("vlm", "red"), ("long", "")):
            try:
                r = json.load(open(f"{sys.argv[1]}/{e}-{m}-{load}.json"))
                if not (r["ok"] and r["outputs"][0].strip() and want in r["outputs"][0].lower()):
                    bad.append(f"{e} {m} {load}: {str(r.get('error') or r['outputs'][0])[:100]}")
            except Exception as x:
                bad.append(f"{e} {m} {load}: {type(x).__name__}")
print("smoke:", "passed" if not bad else bad)
sys.exit(bool(bad))
PY
[ -e $W/STOP ] || resubmit -o $W/logs/tune-%j.log $W/code/tune.sbatch
