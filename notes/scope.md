# Comparison scope (proposal)

Drafted 2026-12-31 and confirmed by the study owner the same day. Nothing is frozen or measured. Model facts come from Basalt's [model index](https://github.com/jesdga95/basalt/blob/main/docs/models/index.md) on `main`; engine support for the phase 1 models is listed below.

## H-001: models on one RTX PRO 6000

| Phase | Model | Type | Basalt pack | Images |
| --- | --- | --- | --- | --- |
| 1 | Qwen3.8-27B | dense | NVFP4 (from QUASAR's checkpoint) | yes |
| 1 | Qwen4-35B-A3B | MoE | NVFP4, MXFP8 | yes |
| 2 | Gemma 4 31B | dense | NVFP4 | yes |
| 2 | Gemma 4 26B A4B | MoE | NVFP4 | yes |
| 2 | Muse Glimmer 1.5 30B | dense | NVFP4 (from Meta's NVFP4 release) | yes |
| 3 | Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash or Hy4-flash | large MoE | see model index | yes |

Left out for now: GLM-5.3-Flash (one sequence at a time), ERNIE-5.5-Flash (one slot per pass), Inkling 2 Mini, Mistral 5 Nano (preview), Qwen3.6-35B-A3B (deprecated).

## Phase 1 engine support

Read from model cards and source on 2026-12-31 (vLLM v0.36.0, SGLang v1.0.1 were the latest releases). Nothing was loaded or run.

| Checkpoint | Basalt | vLLM | SGLang |
| --- | --- | --- | --- |
| [QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) (compressed-tensors) | published pack is built from it; a few small projections are rounded to BF16 | card gives the command (`vllm>=0.27`) | model code and a card tag; loading not confirmed |
| [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (modelopt, mixed precision) | `convert.py --checkpoint` keeps its expert codes and scales; the published pack is rounded from BF16 and must not be used here | architecture registered; loading NVFP4 not confirmed (the recipe names FP8) | card gives the command (2 GPUs in the example) |

Not checked: TensorRT-LLM, llama.cpp, the phase 2 and 3 models.

## Cases

| Case | Levels | Measure |
| --- | --- | --- |
| Short prompt, long output | batch | output tokens/s |
| Long prompt, short output | batch | job time, prompt tokens/s |
| Image understanding | batch | output tokens/s |
| Batch (primary) | all requests submitted at once; batch size tuned (Basalt `--max-running`, default 1, up to 64 on models that allow it) | throughput |
| Concurrency | 1, 8, 32, 64 requests kept in flight | throughput, request time |
| Speculative decoding | off, on | throughput and output quality |

Programs: Basalt, vLLM, SGLang; TensorRT-LLM and llama.cpp where the same quantization can be run.

Several processes under MPS are not a main case: a one-run pilot in research-gpu-colocation had one batched process ahead of them.

Phase 2 adds [Infernix](https://github.com/Wallawalla47/Infernix), another engine for Blackwell (S-002, its author's own numbers on an RTX 5090). It is reported and is not part of H-001.

Lossy Basalt flags stay off. Output quality is checked next to every speed number.

## H-002: L40S study repeated on RTX PRO 6000

Qwen3-8B (text), Whisper large-v3-turbo (speech), FLUX.2 klein 4B (image generation), Qwen3-VL-8B (image understanding), with the programs of research-inference-engines. Basalt reads no audio and generates no images (its README and docs on `main`, 2026-12-31), so speech recognition and image generation are compared among the other programs only. Its image support is input only.
