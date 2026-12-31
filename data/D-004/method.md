# D-004 Collection protocol

Timed rounds on one NVIDIA RTX PRO 6000 Blackwell (Explorer, partition `sharing`; the job checks the GPU name and that CUDA starts). Five rounds per workload; a round runs every program at its default and its tuned settings, each in a fresh process, in an order shuffled with `20261231:<workload>:<round>`. A round that does not fit a one-hour job continues in another job on the same node. A card CUDA cannot use counts for nothing.

Programs, versions and images are those of the L40S study (`tools/h002/hpc/probe/images.txt`, its Apptainer files), with its model revisions (`models.txt`), measured inputs, warm-up items and diffusers and faster-whisper environments, all read from that study's scratch folder, bound read-only. No program version was changed for Blackwell; a program that cannot run is recorded as failed.

Scripts: `tools/h002/hpc/` (copied from the L40S study's `tools/hpc`; `round/round.sbatch` and `trial/launch.sh` changed for this card and the read-only folder), order and settings in `hpc/round/plan.tsv` (written by `tools/h002/plan.py`). Results are collected by `tools/h002/collect.py`; each row records the commit of the scripts, the driver, the node and the program version.
