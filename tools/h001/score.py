#!/usr/bin/env python3
"""score.py RESULT.json INPUTS.json TOKENIZER_DIR: adds output_tokens, throughput and accuracy to RESULT."""
import json, re, sys
from pathlib import Path

from transformers import AutoTokenizer


def number(text):
    found = re.findall(r"\\boxed\{([^{}]*)\}", text) or re.findall(r"-?\$?\d[\d,]*(?:\.\d+)?", text)
    if not found:
        return None
    s = re.sub(r"[^0-9.\-]", "", found[-1]).rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def letter(text):
    found = re.findall(r"[Aa]nswer\s*(?:is)?\s*[:\-]?\s*\**\(?([A-J])\b", text) or re.findall(r"\b([A-J])\b", text)
    return found[-1] if found else None


path, inputs, tokenizer = sys.argv[1:4]
res = json.loads(Path(path).read_text())
if res.get("ok"):
    rows = json.loads(Path(inputs).read_text())
    tok = AutoTokenizer.from_pretrained(tokenizer)
    res["output_tokens"] = sum(len(tok(o, add_special_tokens=False).input_ids) for o in res["outputs"])
    res["throughput"] = res["output_tokens"] / res["run_s"]
    if res["workload"] == "vlm":
        right = [letter(o) == r["answer"] for o, r in zip(res["outputs"], rows)]
    else:
        right = [number(o) == float(r["answer"]) for o, r in zip(res["outputs"], rows)]
    res["accuracy"] = sum(right) / len(right)
    Path(path).write_text(json.dumps(res))
    print(f"SCORE tokens={res['output_tokens']} tok/s={res['throughput']:.1f} accuracy={res['accuracy']:.4f}")
