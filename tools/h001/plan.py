#!/usr/bin/env python3
"""plan.tsv from rules/h001-tuning-space.yaml: cell, engine, trial, settings.

Trial 1 is the default; the others are drawn with the seed of rules/measurement.yaml. Rows are ordered so that
every program of a cell advances together and cells finish one after another.
"""
import json, random
from pathlib import Path

import yaml

here = Path(__file__).resolve().parent
root = here.parent.parent
rules = yaml.safe_load((root / "rules/measurement.yaml").read_text())["params"]
space = yaml.safe_load((root / "rules/h001-tuning-space.yaml").read_text())["params"]
rows = []
for model in ("q38", "q4"):
    for load in ("short", "vlm", "long"):
        drawn = {}
        for engine, settings in space["vlm" if load == "vlm" else "short_and_long"].items():
            rng = random.Random(f"{rules['seed']}-{model}-{load}-{engine}")
            drawn[engine] = [{}] + [{k: rng.choice(v) for k, v in settings.items() if not (k == "ple_io" and model != "q4")}
                                    for _ in range(rules["tuning_trials"] - 1)]
        for n in range(rules["tuning_trials"]):
            for engine, trials in drawn.items():
                rows.append(f"{model}\t{load}\t{engine}\t{n + 1}\t{json.dumps(trials[n], separators=(',', ':'))}")
(here / "plan.tsv").write_text("\n".join(rows) + "\n")
print(len(rows), "trials")
