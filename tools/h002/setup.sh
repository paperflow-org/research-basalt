#!/bin/bash
# Run on the cluster (control only): a work folder that reads the L40S study's images, weights, environments and
# inputs through links, without writing there, plus a small input set for the smoke run.
set -euo pipefail
SOURCE=/scratch/$USER/research-inference-engines
BASE=/scratch/$USER/research-basalt/h002
W=$BASE/work
mkdir -p "$W/inputs/smoke" "$W/homes" "$W/logs"
for d in sif models venvs max-contrib; do ln -sfn "$SOURCE/$d" "$W/$d"; done
ln -sfn "$SOURCE/inputs/measured" "$W/inputs/measured"
module load python/3.13.5
python3 - "$SOURCE/inputs" "$W/inputs/smoke" <<'PY'
import json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
for w, n in (("text", 16), ("asr", 16), ("image", 8), ("vlm", 16)):
    (out / f"{w}.json").write_text(json.dumps(json.loads((src / "tuning" / f"{w}.json").read_text())[:n]))
    (out / f"{w}-warmup.json").write_text((src / "tuning" / f"{w}-warmup.json").read_text())
PY
ln -sfn "$SOURCE/inputs/tuning/asr.npz" "$W/inputs/smoke/asr.npz"
ls -l "$W" "$W/inputs/smoke"
