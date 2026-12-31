#!/usr/bin/env python3
"""Inputs of rules/measurement.yaml (measured_inputs, tuning_inputs) with its seed, plus warm-up items.

Usage: prepare.py OUT_DIR TOKENIZER_DIR. Article length is counted with TOKENIZER_DIR's tokenizer
(Qwen3.8-27B's), and both checkpoints get the same inputs.
"""
import base64, io, json, random, re, sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image
from transformers import AutoTokenizer

SEED, TARGET, WARMUP = 20261231, 16000, 16
GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")
CNN = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
MMMU = ("MMMU/MMMU", "876ce5cb130f7f7e290ce4d9984357737d4db5cf")
TEXT_ASK = "\nPlease reason step by step, and put your final answer within \\boxed{}."
VLM_ASK = "\nThink step by step, then end your reply with 'Answer: <letter>'."
out, tok = Path(sys.argv[1]), AutoTokenizer.from_pretrained(sys.argv[2])


def read(repo, name):
    return pq.read_table(hf_hub_download(repo[0], name, repo_type="dataset", revision=repo[1])).to_pylist()


def gsm(rows):
    return [{"prompt": r["question"] + TEXT_ASK, "image": None, "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
            for r in rows]


def long(questions, articles):
    order = random.Random(SEED).sample(range(len(articles)), len(articles))
    rows, i = [], 0
    for q in gsm(questions):
        parts, used = [], len(tok(q["prompt"]).input_ids)
        while True:
            a = articles[order[i % len(order)]]["article"]
            n = len(tok(a).input_ids) + 2
            i += 1
            if used + n > TARGET:
                break
            parts.append(a); used += n
        rows.append({**q, "prompt": "\n\n".join(parts) + "\n\nQuestion: " + q["prompt"]})
    return rows


def mmmu(split):
    found = []
    for name in sorted(n for n in list_repo_files(MMMU[0], repo_type="dataset", revision=MMMU[1])
                       if n.split("/")[-1].startswith(split + "-") and n.endswith(".parquet")):
        for r in read(MMMU, name):
            if r["question_type"] == "multiple-choice" and r["image_1"] and not any(r.get(f"image_{k}") for k in range(2, 8)):
                found.append(r)
    rows = []
    for r in sorted(found, key=lambda r: r["id"]):
        png = io.BytesIO()
        Image.open(io.BytesIO(r["image_1"]["bytes"])).convert("RGB").save(png, "PNG")
        options = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(__import__("ast").literal_eval(r["options"])))
        question = re.sub(r"<image \d>", "the image", r["question"])
        rows.append({"prompt": f"{question}\n{options}{VLM_ASK}", "image": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode(), "answer": r["answer"]})
    return rows


def save(name, rows):
    (out / f"{name}.json").write_text(json.dumps(rows))
    print(name, len(rows))


out.mkdir(parents=True, exist_ok=True)
test, train = read(GSM8K, "main/test-00000-of-00001.parquet"), read(GSM8K, "main/train-00000-of-00001.parquet")
rng = random.Random(SEED)
drawn = rng.sample(range(len(train)), 500 + 50 + 2 * WARMUP)
pick = lambda a, b: [train[i] for i in drawn[a:b]]
articles = {s: read(CNN, f"3.0.0/{s}-00000-of-00001.parquet") for s in ("test", "validation")}
save("measured-short", gsm(test))
save("tuning-short", gsm(pick(0, 500)))
save("measured-long", long([test[i] for i in random.Random(SEED).sample(range(len(test)), 200)], articles["test"]))
save("tuning-long", long(pick(500, 550), articles["validation"]))
save("warmup-short", gsm(pick(550, 566)))
save("warmup-long", long(pick(566, 582), articles["validation"]))
dev = mmmu("dev")
save("measured-vlm", mmmu("validation"))
save("tuning-vlm", dev)
save("warmup-vlm", random.Random(SEED).sample(dev, WARMUP))
