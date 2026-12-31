# AGENTS.md

A Paperflow study (`STUDY.yaml`, name `basalt`) of how fast [Basalt](https://github.com/jesdga95/basalt) runs on NVIDIA Blackwell. The repository root is the study root.

## Rules

- Change the study with the `paperflow` CLI and the `paperflow-org:paperflow` Skill Kit declared in `.hagicode/project.yaml`. Do not copy those skills into this repository.
- One GPU per run. The workload is offline batch inference; no online serving load tests.
- Freeze a decision rule before its data is collected.
- Record the version of each piece of software, the weights and precision it ran, the GPU model and the driver with every measurement.
- Keep compute utilization and memory occupancy apart.
- Write everything in English. Commit subjects use conventional prefixes (`feat:`, `docs:`, `chore:`).
- Do not commit model weights, corpora, `.paperflow/`, secrets or account details.
- GPU runs go to the Explorer cluster (Slurm). Do not start them unless asked.
- `origin` is the local Git server, which relays `main` to GitHub. Push to `origin`; never force-push.

## Checks

```sh
paperflow validate
paperflow verify
```
