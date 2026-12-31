"""Write D-003 and D-004 from the L40S study's tuning data and the cluster's run summaries.

Usage: python3 tools/h002/collect.py ../research-inference-engines smoke.jsonl rounds.jsonl
smoke.jsonl and rounds.jsonl are $WORK/smoke/trials.jsonl and $WORK/rounds/trials.jsonl from the cluster.
D-003: raw/carried.jsonl, the L40S tuning trials whose settings are run here (lines copied unchanged from that
study's data/D-001), and raw/smoke.jsonl, the check on the RTX PRO 6000 before the first round; derived/*.csv.
D-004: raw/rounds.jsonl and derived/rounds.csv.
"""
import csv, json, re, sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
source, smoke, rounds = map(Path, sys.argv[1:4])
probe = Path(__file__).resolve().parent / "hpc/probe"
pairs = lambda name: [line.split() for line in (probe / name).read_text().splitlines() if line.strip()]
IMAGES = {p[0]: p[1] for p in pairs("images.txt")}
REVISIONS = {repo.split("/")[-1]: f"{repo}@{rev}" for repo, rev in pairs("models.txt")}
MODEL = {"text": "Qwen3-8B", "asr": "whisper-large-v3-turbo", "image": "FLUX.2-klein-4B", "vlm": "Qwen3-VL-8B-Instruct"}
PRECISION = {"text": "bfloat16", "asr": "float16", "image": "bfloat16", "vlm": "bfloat16"}  # batch-settings
PACKAGE = {"vllm": "vllm", "sglang": "sglang", "trtllm": "tensorrt[_-]llm", "lmdeploy": "lmdeploy", "max": "max",
           "vllm-omni": "vllm-omni", "diffusers": "diffusers", "faster-whisper": "faster-whisper"}
COLUMNS = ["trial_id", "program", "version", "model", "precision", "workload", "round", "config", "order", "trial",
           "settings", "failed", "error", "throughput", "work", "work_unit", "run_s", "quality", "quality_metric",
           "peak_memory_mib", "node", "driver", "job", "code"]


def version(engine, listed):
    found = re.search(rf"(?<![\w-]){PACKAGE[engine]}(?:==| )\s*([\w.+]+)", listed, re.IGNORECASE)
    return found.group(1) if found else IMAGES[engine].rsplit(":", 1)[1]


def table_row(r):
    return {**r, "program": r["engine"], "model": REVISIONS[MODEL[r["workload"]]], "precision": PRECISION[r["workload"]],
            "version": version(r["engine"], r["versions"]), "trial": r["trial_number"],
            "settings": json.dumps(r["settings"], separators=(",", ":")), "failed": "false" if r["ok"] else "true"}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write(dataset, stem, rows, columns=COLUMNS):
    folder = root / "data" / dataset
    (folder / "raw").mkdir(exist_ok=True)
    (folder / "derived").mkdir(exist_ok=True)
    (folder / f"raw/{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with open(folder / f"derived/{stem}.csv", "w", newline="") as f:
        out = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
        out.writeheader()
        out.writerows(table_row(r) for r in rows)
    print(dataset, stem, len(rows), "rows,", sum(not r["ok"] for r in rows), "failed,",
          sum(r["ok"] and "throughput" not in r for r in rows), "not scored")


# the trial each configuration comes from, as the L40S study's round plan names it
used = {}
for line in (source / "tools/hpc/round/plan.tsv").read_text().splitlines():
    workload, _, engine, config, _, trial, _ = line.split("\t")
    used[(workload, engine, int(trial))] = config
carried = [r for r in read(source / "data/D-001/raw/trials.jsonl")
           if (r["workload"], r["engine"], r["trial_number"]) in used]
for r in carried:
    r["config"] = used[(r["workload"], r["engine"], r["trial_number"])]
write("D-003", "carried", sorted(carried, key=lambda r: r["trial_id"]))
write("D-003", "smoke", sorted(read(smoke), key=lambda r: r["trial_id"]))
write("D-004", "rounds", sorted(read(rounds), key=lambda r: r["trial_id"]))
