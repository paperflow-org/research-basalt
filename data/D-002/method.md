# D-002 Collection protocol

Timed rounds of H-001, as `rules/measurement.yaml` (definition `round`) says. Code: `tools/h001/`.

## Steps

1. `round.sbatch` runs one round of one cell in one job on one RTX PRO 6000 Blackwell: every program at its tuned configuration (see D-001), each in a fresh process, warmed up on 16 items, in an order shuffled with the round number as seed. The inputs are the measured inputs.
2. `collect.py summary` and `collect.py write` make `raw/rounds.jsonl` and `derived/rounds.csv`.

## Points the rule does not settle

Written down on 2026-12-31, before any trial or round had run.

- Quality is judged once, on the tuning inputs, where the default configurations run (D-001). The rounds record accuracy on the measured inputs, and P-001 shows it, but it does not remove a program.
- A program runs a cell comparably only when all five of its rounds succeeded. Otherwise it is left out, and the cell is undecided when Basalt or both other programs are left out.
- A round that the one-hour job limit cuts is thrown away and run again, at most twice. A round cut twice is not measured.
