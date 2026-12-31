#!/usr/bin/env python3
"""Build P-001 (Basalt's lead in each cell) and P-002 (count of outcomes) as rules/measurement.yaml says.

Usage: python3 -B tools/analysis/h001.py   (reads data/D-001 and D-002, writes products/P-00[12]/data.csv)

The rule does not say what a failed or cut round does to a cell. Here a program runs a cell comparably only when
it has a tuned configuration and all five rounds of it succeeded; this was written down before any round ran.
"""
import csv, json, math, sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "tools/h001"))
from choose import ENGINES, MARGIN, TRIALS, choose  # noqa: E402

params = yaml.safe_load((root / "rules/measurement.yaml").read_text())["params"]
assert MARGIN == {k.removesuffix("_accuracy"): v for k, v in params["quality_margin"].items()}
assert TRIALS == params["tuning_trials"]
ROUNDS, THRESHOLD, T = params["rounds"], params["lead_threshold"], params["t_quantile"]
MODELS = {"q38": "Qwen3.8-27B", "q4": "Qwen4-35B-A3B"}


def read(path):
    return [json.loads(x) for x in (root / path).read_text().splitlines() if x]


def gmean(v):
    return math.exp(sum(map(math.log, v)) / len(v))


def mean_accuracy(runs):
    return round(sum(r["accuracy"] for r in runs.values()) / len(runs), 4)


def cell(model, load, chosen, rounds):
    done = {}
    for r in rounds:
        if (r["model"], r["workload"]) == (model, load) and r["ok"] and chosen.get((model, load, r["engine"])) == r["trial"]:
            done.setdefault(r["engine"], {})[r["round"]] = r
    full = {e: v for e, v in done.items() if len(v) == ROUNDS}
    speed = {e: gmean([r["throughput"] for r in v.values()]) for e, v in full.items()}
    others = [e for e in ENGINES[1:] if e in full]
    row = {"model": MODELS[model], "workload": load, "outcome": "undecided", "programs": " ".join(sorted(full))}
    if "basalt" in full:
        row.update(basalt_throughput=round(speed["basalt"], 2), basalt_accuracy=mean_accuracy(full["basalt"]))
    if others:
        best = max(others, key=speed.get)
        row.update(other=best, other_throughput=round(speed[best], 2), other_accuracy=mean_accuracy(full[best]))
    if "basalt" in full and others:
        logs = [math.log(full["basalt"][i]["throughput"] / full[best][i]["throughput"]) for i in range(1, ROUNDS + 1)]
        mean = sum(logs) / ROUNDS
        half = T * math.sqrt(sum((x - mean) ** 2 for x in logs) / (ROUNDS - 1) / ROUNDS)
        low, high = math.expm1(mean - half), math.expm1(mean + half)
        row.update(lead=round(math.expm1(mean), 4), lead_low=round(low, 4), lead_high=round(high, 4),
                   outcome="holds" if low > THRESHOLD else "fails" if high <= THRESHOLD else "undecided")
    return row


def write(product, rows, columns):
    folder = root / "products" / product
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "data.csv", "w", newline="") as f:
        out = csv.DictWriter(f, columns, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def main():
    trials = read("data/D-001/raw/trials.jsonl")
    chosen = choose({(r["model"], r["workload"], r["engine"], r["trial"]): r for r in trials})
    rounds = read("data/D-002/raw/rounds.jsonl")
    table = [cell(m, w, chosen, rounds) for m in MODELS for w in ("short", "long", "vlm")]
    write("P-001", table, ["model", "workload", "programs", "basalt_throughput", "other", "other_throughput", "lead",
                           "lead_low", "lead_high", "basalt_accuracy", "other_accuracy", "outcome"])
    count = {o: sum(r["outcome"] == o for r in table) for o in ("holds", "fails", "undecided")}
    write("P-002", [{"scope": "all", "holding": count["holds"], "failing": count["fails"], "undecided": count["undecided"]}],
          ["scope", "holding", "failing", "undecided"])
    for r in table:
        print(r["model"], r["workload"], r["outcome"], r.get("lead", ""))


if __name__ == "__main__":
    main()
