"""Write hpc/round/plan.tsv: every program of each workload at the default and tuned settings of the L40S study.

Usage: python3 tools/h002/plan.py ../research-inference-engines
The settings, the tuning trial they come from and the seconds a run may need are taken from that study's
tools/hpc/round/plan.tsv (rules/measurement.yaml, definition l40s_repeat: tuned settings are carried over,
nothing is tuned again). The order of a round is shuffled with this study's seed, the workload and the round.
"""
import random, sys
from pathlib import Path

import yaml

here = Path(__file__).resolve().parent
params = yaml.safe_load((here.parents[1] / "rules/measurement.yaml").read_text())["params"]
source = Path(sys.argv[1]) / "tools/hpc/round/plan.tsv"
# workload, round, engine, config, seconds, tuning trial, settings; the settings are the same in every round
base = sorted(line.split("\t") for line in source.read_text().splitlines() if line.split("\t")[1] == "1")
lines = []
for workload in ("text", "asr", "image", "vlm"):
    for r in range(1, params["rounds"] + 1):
        order = [row for row in base if row[0] == workload]
        random.Random(f"{params['seed']}:{workload}:{r}").shuffle(order)
        lines += ["\t".join([workload, str(r), *row[2:]]) for row in order]
(here / "hpc/round/plan.tsv").write_text("".join(line + "\n" for line in lines))
print(len(lines), "runs,", len(base), "configurations")
