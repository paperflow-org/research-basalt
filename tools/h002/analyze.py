"""Build P-003 (gap per workload) and P-004 (count of outcomes) from D-004.

Usage: python3 tools/h002/analyze.py
The gap, its interval and comparable quality are those of the L40S study (research-inference-engines,
rules/measurement.yaml version 5: definitions gap and comparable_quality, params below; its
tools/analysis/gaps.py). The outcome of a workload is that of rules/measurement.yaml of this study,
definition l40s_repeat. As there, a program's geometric mean is over its successful rounds, and the ratio is
taken in the rounds where both the fastest and the slowest succeeded.
"""
import csv, json, math
from pathlib import Path

import yaml

root = Path(__file__).resolve().parents[2]
params = yaml.safe_load((root / "rules/measurement.yaml").read_text())["params"]
LIMIT, T = params["gap_threshold"], params["t_quantile"]
MARGIN = {"text": 0.01, "asr": 0.01, "vlm": 0.05, "image": 0.99}  # L40S quality_margin
TASKS = {"text": "Text", "asr": "Speech", "image": "Image generation", "vlm": "Image understanding"}
rows = [json.loads(line) for line in (root / "data/D-004/raw/rounds.jsonl").read_text().splitlines()]


def gmean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def comparable(workload, quality):
    if workload == "image":
        ref = quality[("diffusers", "default")]
        return {k for k, q in quality.items() if q >= MARGIN["image"] * ref - 1e-9}
    best = (min if workload == "asr" else max)(q for (_, config), q in quality.items() if config == "default")
    return {k for k, q in quality.items() if (q - best if workload == "asr" else best - q) <= MARGIN[workload] + 1e-9}


def gap(workload, config):
    ok = [r for r in rows if r["workload"] == workload and r["ok"]]
    quality = {}
    for r in ok:
        quality.setdefault((r["engine"], r["config"]), []).append(r["quality"])
    keep = comparable(workload, {k: sum(v) / len(v) for k, v in quality.items()})
    speed = {}
    for r in ok:
        if r["config"] == config and (r["engine"], config) in keep:
            speed.setdefault(r["engine"], {})[r["round"]] = r["throughput"]
    if len(speed) < 2:
        return None
    mean = {e: gmean(list(v.values())) for e, v in speed.items()}
    fast, slow = max(mean, key=mean.get), min(mean, key=mean.get)
    logs = [math.log(speed[fast][i] / speed[slow][i]) for i in sorted(set(speed[fast]) & set(speed[slow]))]
    n = len(logs)
    if n < 2:
        return None
    centre = sum(logs) / n
    half = T * math.sqrt(sum((x - centre) ** 2 for x in logs) / (n - 1) / n)
    return {"engines": len(mean), "fastest": fast, "slowest": slow, "rounds": n, "gap": math.expm1(centre),
            "low": math.expm1(centre - half), "high": math.expm1(centre + half)}


def write(product, table):
    folder = root / "products" / product
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "data.csv", "w", newline="") as f:
        out = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(table)


table = []
for workload, task in TASKS.items():
    row = {"workload": workload, "task": task}
    run = {r["engine"] for r in rows if r["workload"] == workload and r["ok"]}
    row["programs_run"] = len(run)
    row["programs_failed"] = " ".join(sorted({r["engine"] for r in rows if r["workload"] == workload} - run))
    row["failed_runs"] = sum(r["workload"] == workload and not r["ok"] for r in rows)
    for config in ("default", "tuned"):
        g = gap(workload, config)
        for k in ("engines", "fastest", "slowest", "rounds", "gap", "low", "high"):
            name = f"gap_{config}" if k == "gap" else f"gap_{config}_{k}" if k in ("low", "high") else f"{k}_{config}"
            row[name] = "" if not g else round(g[k], 4) if isinstance(g[k], float) else g[k]
    tuned = gap(workload, "tuned")
    row["outcome"] = ("excluded" if len(run) < 2 else "undecided" if not tuned else
                      "holds" if tuned["low"] > LIMIT else "fails" if tuned["high"] <= LIMIT else "undecided")
    table.append(row)
    print(workload, row["outcome"], tuned)
write("P-003", table)
count = {o: sum(r["outcome"] == o for r in table) for o in ("holds", "fails", "excluded", "undecided")}
write("P-004", [{"scope": "all", "holding": count["holds"], "failing": count["fails"], "excluded": count["excluded"],
                 "undecided": count["undecided"]}])
print(count)
