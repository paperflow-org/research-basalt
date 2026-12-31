#!/usr/bin/env python3
"""The tuned configuration of each program in each cell (rules/measurement.yaml, definitions quality and tuning).

A program is chosen for a cell only when all the trials of the cell exist, since the quality reference is the best
default (trial 1) accuracy of any program in the cell. A trial is comparable when its accuracy on the tuning inputs
is within quality_margin of that reference. The tuned configuration is the comparable trial with the highest
throughput; a tie goes to the lower trial number.

Usage: choose.py WORK   writes WORK/chosen.tsv (model, workload, engine, trial, settings) and prints it.
"""
import json, sys
from pathlib import Path

ENGINES = ("basalt", "vllm", "sglang")
# rules/measurement.yaml, params.quality_margin and tuning_trials; tools/analysis/h001.py checks they agree
MARGIN = {"short": 0.01, "long": 0.05, "vlm": 0.05}
TRIALS = 20


def scored(row):
    return bool(row and row.get("ok") and "throughput" in row)


def choose(rows):
    """rows: {(model, workload, engine, trial): result}. Returns {(model, workload, engine): trial}."""
    chosen = {}
    for model, load in sorted({k[:2] for k in rows}):
        mine = {e: {n: rows[(model, load, e, n)] for n in range(1, TRIALS + 1) if (model, load, e, n) in rows}
                for e in ENGINES}
        if any(len(v) < TRIALS for v in mine.values()):
            continue
        defaults = [mine[e][1]["accuracy"] for e in ENGINES if scored(mine[e][1])]
        if not defaults:
            continue
        for engine, trials in mine.items():
            keep = [n for n, r in trials.items() if scored(r) and r["accuracy"] >= max(defaults) - MARGIN[load] - 1e-9]
            if keep:
                chosen[(model, load, engine)] = max(sorted(keep), key=lambda n: trials[n]["throughput"])
    return chosen


def main():
    work = Path(sys.argv[1])
    settings, rows = {}, {}
    for line in (Path(__file__).resolve().parent / "plan.tsv").read_text().splitlines():
        model, load, engine, n, s = line.split("\t")
        key = (model, load, engine, int(n))
        settings[key] = s
        res = work / "tune" / f"{model}__{load}__{engine}__{n}.json"
        if res.is_file() and res.stat().st_size:
            rows[key] = json.loads(res.read_text())
    lines = [f"{m}\t{w}\t{e}\t{n}\t{settings[(m, w, e, n)]}" for (m, w, e), n in choose(rows).items()]
    (work / "chosen.tsv").write_text("".join(x + "\n" for x in lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
