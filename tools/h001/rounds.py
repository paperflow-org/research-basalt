#!/usr/bin/env python3
"""rounds.py WORK: the next round to run. Prints "model workload round", then one "engine<TAB>trial<TAB>settings"
line per program in the order of the round (shuffled with the round number as seed). Prints nothing when every
round of every chosen cell is done or has been cut CUTS times."""
import random, sys
from pathlib import Path

ROUNDS, CUTS = 5, 2
work = Path(sys.argv[1])
cells = {}
for line in (work / "chosen.tsv").read_text().splitlines():
    model, load, engine, n, settings = line.split("\t")
    cells.setdefault((model, load), {})[engine] = (n, settings)
for number in range(1, ROUNDS + 1):
    for (model, load), programs in cells.items():
        folder = work / "rounds" / f"{model}__{load}__r{number}"
        cut = folder / "cut"
        if (folder / "done").exists() or (cut.exists() and len(cut.read_text().split()) >= CUTS):
            continue
        # a cell without Basalt, or without both of the others, is undecided whatever it measures
        if "basalt" not in programs or len(programs) < 2:
            continue
        order = [e for e in ("basalt", "vllm", "sglang") if e in programs]
        random.Random(number).shuffle(order)
        print(model, load, number)
        for e in order:
            print(e, *programs[e], sep="\t")
        sys.exit()
