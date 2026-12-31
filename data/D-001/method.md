# D-001 Collection protocol

Tuning trials of H-001, collected as `rules/measurement.yaml` (definition `tuning`) and `rules/h001-tuning-space.yaml` say. Code: `tools/h001/`.

## Steps

1. `prepare.sbatch` builds the inputs and warm-up items once, so every program reads the same files.
2. `plan.py` writes `plan.tsv`: 20 trials for each of the 18 pairs of cell and program, 360 in all, with the draws fixed by the seed.
3. `tune.sbatch` runs the trials on one RTX PRO 6000 Blackwell, one process per trial: load, warm up on 16 items, then the timed run. A job on another GPU stops at once. A trial cut off by the end of its job, or whose container did not start, is run again and is not counted. Any other trial without a result counts as failed.
4. `score.py` adds output tokens, throughput and accuracy after each trial.
5. `collect.py summary` (on the cluster) and `collect.py write` (here) make `raw/trials.jsonl` and `derived/trials.csv`.

## Where the jobs run

- Each job has one GPU, 8 CPUs and 96 GB of memory in partition `sharing`.
- Both container images and the weights are copied to the node's local NVMe disk before anything is timed; scratch is too slow to load from. Every program reads from the same disk.
- A job first checks the GPU name and that CUDA starts (`cuInit`). On nodes d4075 and d4078 `cuInit` returns 999, and on d4075 opening `/dev/nvidia-uvm` fails with `EIO` (jobs 13168957, 13169897, 13170633), so both nodes are excluded.
- Basalt's Qwen4-35B-A3B pack was converted from `RadixArk/Qwen4-35B-A3B-NVFP4` by `convert.sbatch`, with the converter from the source at the release's commit.

Model outputs stay in cluster scratch and are not part of the study; each row keeps their SHA-256.

## Choice of the tuned configuration

`tools/h001/choose.py`, used by the round jobs and by the analysis:

- A cell is chosen only when all 60 of its trials exist.
- The quality reference is the highest accuracy among the cell's three default trials, on the tuning inputs.
- A trial is comparable when its accuracy is within `quality_margin` of the reference. The tuned configuration is the comparable trial with the highest throughput; a tie goes to the lower trial number.
- A program with no comparable trial cannot run the cell comparably.
