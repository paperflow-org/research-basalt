# D-003 Collection protocol

H-002 carries the tuned settings of the L40S study over (`rules/measurement.yaml`, definition `l40s_repeat`), so nothing is tuned on the RTX PRO 6000.

- `raw/carried.jsonl`: the tuning trials of research-inference-engines (its `data/D-001`, commit 467065b) whose settings are run here, default and tuned, copied unchanged. Their throughput and quality are L40S results and say nothing about Blackwell.
- `raw/smoke.jsonl`: every configuration run once on a few tuning inputs (16 per workload, 8 prompts for image generation) on an RTX PRO 6000 Blackwell before the first round, to see that each program starts. It is not a measurement and enters no result.

`tools/h002/collect.py` writes both.
