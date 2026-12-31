#!/usr/bin/env python3
"""One program, one checkpoint, one workload, one configuration, one process (rules/measurement.yaml).

Usage: trial.py ENGINE MODEL WORKLOAD INPUTS.json RESULT.json. SETTINGS (environment) is a JSON object of
rules/h001-tuning-space.yaml settings; a missing setting or "default" means unset. WARMUP is the number of
items of INPUTS-warmup.json run first, untimed. Timing runs from the first input handed to the program to the
last output returned; loading and warm-up do not count.
"""
import base64, json, os, socket, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W = Path(os.environ.get("H001_WORK") or f"/scratch/{os.environ.get('USER')}/research-basalt/h001")
MODELS = Path(os.environ.get("H001_MODELS") or W / "models")  # the job's copy on the node's disk
CHECKPOINT = {"q38": MODELS / "q38", "q4": MODELS / "q4"}
PACK = {"q38": MODELS / "q38-basalt/Qwen3.8-27B-QUASAR-NVFP4.basalt", "q4": MODELS / "q4-basalt/Qwen4-35B-A3B-NVFP4.basalt"}
BASALT = Path(os.environ.get("BASALT_DIR") or W / "basalt/v0.12.0") / "bin/basalt"
OUTPUT_LIMIT = {"short": 1024, "long": 512, "vlm": 1024}
LENGTH_LIMIT = {"short": 4096, "long": 20480, "vlm": 32768}  # prompt plus output, the same in every program
S = {k: v for k, v in json.loads(os.environ.get("SETTINGS") or "{}").items() if v != "default"}
SERVERS = []


def pick(*names):
    return {n: S[n] for n in names if n in S}


def data_url(path):  # prepare.py writes images inline, as data URLs; a path is read
    if path.startswith("data:"):
        return path
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def messages(row):
    if not row.get("image"):
        return [{"role": "user", "content": row["prompt"]}]
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(row["image"])}},
                                         {"type": "text", "text": row["prompt"]}]}]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def basalt(model, workload):
    port = free_port()
    args = [str(BASALT), "serve", str(PACK[model]), "--host", "127.0.0.1", "--port", port, "--web-port", free_port(),
            "--max-context", str(LENGTH_LIMIT[workload]), "--spec", "0"]
    if workload == "vlm":
        args += ["--vision", "dynamic"]
    applied = pick("max_running", "vram_reserve_mib", "vision", *(["ple_io"] if model == "q4" else []))
    for k, v in applied.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    print("serve", args, flush=True)
    srv = subprocess.Popen(args)
    SERVERS.append(srv)
    base = "http://127.0.0.1:" + port
    while True:
        if srv.poll() is not None:
            raise RuntimeError(f"server exited with {srv.returncode}")
        try:
            urllib.request.urlopen(base + "/health", timeout=2)
            break
        except Exception:
            time.sleep(3)

    def one(row):
        body = {"model": model, "messages": messages(row), "temperature": 0, "max_tokens": OUTPUT_LIMIT[workload],
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                res = json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]}")
        return res["choices"][0]["message"].get("content") or "", res.get("usage", {})

    def run(rows):
        with ThreadPoolExecutor(len(rows)) as ex:
            return list(ex.map(one, rows))
    return run, args[3:]


def vllm(model, workload):
    from vllm import LLM, SamplingParams
    kw = {"max_model_len": LENGTH_LIMIT[workload],
          **pick("max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "attention_backend")}
    m = LLM(model=str(CHECKPOINT[model]), **kw)
    sp = SamplingParams(temperature=0, max_tokens=OUTPUT_LIMIT[workload])

    def run(rows):
        outs = m.chat([messages(r) for r in rows], sp, chat_template_kwargs={"enable_thinking": False})
        return [(o.outputs[0].text, {"prompt_tokens": len(o.prompt_token_ids), "completion_tokens": len(o.outputs[0].token_ids)}) for o in outs]
    return run, kw


def sglang(model, workload):
    import sglang as sgl
    from transformers import AutoProcessor, AutoTokenizer
    kw = {"context_length": LENGTH_LIMIT[workload],
          **pick("max_running_requests", "chunked_prefill_size", "mem_fraction_static", "attention_backend")}
    path = str(CHECKPOINT[model])
    m = sgl.Engine(model_path=path, **kw)
    proc = (AutoProcessor if workload == "vlm" else AutoTokenizer).from_pretrained(path)
    sp = {"temperature": 0, "max_new_tokens": OUTPUT_LIMIT[workload]}

    def run(rows):
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["prompt"]}]}]
                if r.get("image") else messages(r) for r in rows]
        prompts = [proc.apply_chat_template(x, tokenize=False, add_generation_prompt=True, enable_thinking=False) for x in msgs]
        extra = {"image_data": [r["image"] for r in rows]} if workload == "vlm" else {}
        outs = m.generate(prompt=prompts, sampling_params=sp, **extra)
        return [(o["text"], o["meta_info"]) for o in outs]
    return run, kw


def main(engine, model, workload, inputs, result):
    t = time.time()
    run, applied = {"basalt": basalt, "vllm": vllm, "sglang": sglang}[engine](model, workload)
    load_s = time.time() - t
    # recorded with every measurement: the program's version, the GPU and its driver
    if engine == "basalt":
        version = subprocess.run([str(BASALT), "--version"], capture_output=True, text=True).stdout.strip()
    else:
        version = __import__(engine).__version__
    gpu, driver = subprocess.run(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version",
                                  "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip().split(", ")
    warmup = int(os.environ.get("WARMUP") or 0)
    if warmup:
        t = time.time()
        run(json.loads((Path(inputs).parent / f"warmup-{workload}.json").read_text())[:warmup])
        print("warm-up", round(time.time() - t, 1), "s", flush=True)
    rows = json.loads(Path(inputs).read_text())
    t = time.perf_counter()
    out = run(rows)
    run_s = time.perf_counter() - t
    if len(out) != len(rows):
        raise RuntimeError(f"{len(out)} outputs for {len(rows)} inputs")
    Path(result).write_text(json.dumps({
        "ok": True, "engine": engine, "model": model, "workload": workload, "settings": S, "applied": str(applied),
        "version": version, "gpu": gpu, "driver": driver, "load_s": round(load_s, 1), "run_s": round(run_s, 3), "n": len(rows), "warmup_items": warmup,
        "outputs": [o for o, _ in out], "usage": [u for _, u in out]}))
    print("RESULT", engine, model, workload, len(out), "outputs in", round(run_s, 1), "s", flush=True)


def stop():
    for s in SERVERS:
        s.terminate()
    for s in SERVERS:
        try:
            s.wait(30)
        except subprocess.TimeoutExpired:
            s.kill()
    sys.stdout.flush(); sys.stderr.flush()


if __name__ == "__main__":
    try:
        main(*sys.argv[1:6])
    except BaseException as e:
        import traceback
        traceback.print_exc()
        Path(sys.argv[5]).write_text(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:600]}))
        stop()
        os._exit(1)
    stop()
    os._exit(0)  # engines leave threads and worker processes that block a normal exit
