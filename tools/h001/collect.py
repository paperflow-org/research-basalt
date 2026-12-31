#!/usr/bin/env python3
"""D-001 and D-002 from what the cluster jobs leave. Model outputs stay in scratch; their SHA-256 is kept.

collect.py summary WORK                      (cluster) writes WORK/trials.jsonl and WORK/rounds.jsonl
collect.py write trials.jsonl rounds.jsonl   (repository) writes data/D-00[12]/raw and derived
"""
import csv, hashlib, json, sys
from pathlib import Path

KEEP = ("ok", "error", "throughput", "output_tokens", "run_s", "load_s", "n", "warmup_items", "accuracy", "version",
        "gpu", "driver")
COLUMNS = ["trial_id", "program", "version", "model", "workload", "trial", "round", "order", "settings", "failed",
           "error", "throughput", "output_tokens", "run_s", "load_s", "n", "accuracy", "peak_memory_mib", "node",
           "gpu", "driver", "job", "code"]
MODEL = {"q38": "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4@d9354ceb3a72781fe3512805162b50d86e19e815",
         "q4": "RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103d0413640b83981af5b9cb932fd0e6d53"}


def record(path, **more):
    r = json.loads(path.read_text())
    out = {**more, **{k: r[k] for k in KEEP if k in r}}
    if "outputs" in r:
        out["output_sha256"] = hashlib.sha256(json.dumps(r["outputs"]).encode()).hexdigest()
    return out


def tsv(path):
    # the last line of an id wins: an earlier one belongs to a cut round
    return {x.split("\t")[0]: x.split("\t") for x in path.read_text().splitlines()} if path.is_file() else {}


def summary(work):
    code = (work / "code/VERSION").read_text().strip()
    plan = {}
    for line in (work / "code/plan.tsv").read_text().splitlines():
        model, load, engine, n, s = line.split("\t")
        plan[(model, load, engine, int(n))] = json.loads(s)
    runs, trials = tsv(work / "tune/runs.tsv"), []
    for (model, load, engine, n), settings in plan.items():
        ident = f"{model}__{load}__{engine}__{n}"
        res = work / "tune" / f"{ident}.json"
        if not res.is_file() or not res.stat().st_size:
            continue
        x = runs[ident]
        trials.append(record(res, trial_id=ident, engine=engine, model=model, workload=load, trial=n, settings=settings,
                             job=x[1], node=x[2], peak_memory_mib=int(x[5] or 0), code=code))
    runs, rounds = tsv(work / "rounds/runs.tsv"), []
    for done in sorted((work / "rounds").glob("*/done")):
        model, load, number = done.parent.name.split("__")
        for res in sorted(done.parent.glob("*.json")):
            engine = res.stem
            ident = f"{model}__{load}__{engine}__{number}"
            x = runs[ident]
            order, n, driver = x[6].split()
            row = record(res, trial_id=ident, engine=engine, model=model, workload=load, round=int(number[1:]),
                         order=int(order), trial=int(n), settings=plan[(model, load, engine, int(n))],
                         job=x[1], node=x[2], peak_memory_mib=int(x[5] or 0), code=code)
            rounds.append({"driver": driver, **row})
    for name, rows in (("trials", trials), ("rounds", rounds)):
        (work / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(name, len(rows), "rows,", sum(not r["ok"] for r in rows), "failed")


def write(trials, rounds):
    data = Path(__file__).resolve().parents[2] / "data"
    for dataset, stem, source in (("D-001", "trials", trials), ("D-002", "rounds", rounds)):
        rows = sorted((json.loads(x) for x in Path(source).read_text().splitlines() if x), key=lambda r: r["trial_id"])
        (data / dataset / "raw").mkdir(exist_ok=True)
        (data / dataset / "derived").mkdir(exist_ok=True)
        (data / dataset / f"raw/{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with open(data / dataset / f"derived/{stem}.csv", "w", newline="") as f:
            out = csv.DictWriter(f, COLUMNS, extrasaction="ignore", lineterminator="\n")
            out.writeheader()
            out.writerows({**r, "program": r["engine"], "model": MODEL[r["model"]], "failed": str(not r["ok"]).lower(),
                           "settings": json.dumps(r["settings"], separators=(",", ":"))} for r in rows)
        print(dataset, len(rows), "rows")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(Path(sys.argv[2]))
    else:
        write(*sys.argv[2:4])
