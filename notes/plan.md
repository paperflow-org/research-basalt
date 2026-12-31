# Plan

Drafted 2026-12-31. Nothing here is frozen and no speed has been measured.

## Hardware (Explorer cluster)

- Blackwell: NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB, compute capability 12.0, driver 595.58.03. Read with `nvidia-smi` on node d4075 on 2026-12-31 (job 13162353).
- Slurm GRES name `rtx6000`, partition `sharing` (1 h limit). Nodes d4074 and d4075 have 8 such GRES each; only d4075 was checked. d4078 also lists `rtx6000` and its model is unchecked, so a job must check the GPU name before it measures.
- Comparison card: L40S, as in [research-inference-engines](https://github.com/paperflow-org/research-inference-engines).

## Two questions

1. H-001: on one RTX PRO 6000, is Basalt faster than the other inference software on the same model?
2. H-002: on one RTX PRO 6000, does the L40S result (tuning does not close the gap between programs to 20%) still hold?

Basalt does not list the L40S study's models (Qwen3-8B, Whisper large-v3-turbo, FLUX.2 klein 4B, Qwen3-VL-8B), so H-001 and H-002 need different models.

## Open before freezing H-001

- Models. Candidates that Basalt documents: Qwen4-35B-A3B, Qwen3.8-27B, Gemma 4.
- Precision. Basalt loads its own packs, mostly NVFP4. The comparison programs need the same source quantization (for example a public NVFP4 checkpoint), and output quality has to be checked next to speed.
- Comparison programs that can run each chosen model: vLLM, SGLang, TensorRT-LLM, llama.cpp.
- Batch submission: Basalt is driven through its server API; give every program all requests at once.
- Basalt version. It releases often (v0.12.0 on 2026-12-28); pin one commit.

## Open before running on the cluster

- The cluster has glibc 2.34 and Basalt's Linux release archives need 2.38: use an Apptainer image or build from source with the CUDA 13 toolkit.

## Projection

The 96 GB card holds models the 48 GB L40S cannot. Any speed expected from the specifications stays a prediction in a hypothesis until a run measures it.

## Resume here (2026-12-31)

Done: study set up; H-001 and H-002 drafted; comparison scope confirmed ([scope.md](scope.md)); phase 1 engine support read from documents, nothing loaded or run. Where this file and scope.md differ, scope.md is newer.

Next, requested by the study owner and not started: the innovation survey for H-001 and H-002.

1. Run `paperflow next`, then follow the `survey-innovation` Skill.
2. Search for existing speed comparisons of Basalt with vLLM or SGLang on Blackwell, and of engines on RTX PRO 6000 (batch text, speech recognition, image generation).
3. Register the closest work with `paperflow new source`, then record what is new with `paperflow new innovation`. The study owner judges it.

Later: split into questions and freeze the rules; load test on d4075 (needs the owner's approval).
