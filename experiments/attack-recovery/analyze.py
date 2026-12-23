"""Compare starting-share control logs with recovery logs through tick 1500."""
import csv
from pathlib import Path
import sys

control, recovery = map(Path, sys.argv[1:])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("seed recovery feeders predators predator_births hits hits_per_1k_predator_ticks good_bites_per_1k_feeder_ticks".split())
for seed in (3292227156,1101,1102):
    founders = None
    for root, delay in ((control,0),(recovery,5)):
        with (root / f"{seed}-10.csv").open() as f:
            r = next(row for row in csv.DictReader(f) if row["tick"]=="1500")
        assert int(r.get("attack_recovery_ticks",0)) == delay
        with (root / f"{seed}-10.agents.csv").open() as f:
            rows = [a for a in csv.DictReader(f) if int(a["tick"])<=1500]
        start = [a for a in rows if a["event"]=="founder"]
        assert len(start)==100 and (founders is None or founders==start)
        founders = start
        lives = {a["id"]:a for a in rows}
        assert len(lives)==100+int(r["births"])
        def rate(species, count):
            ticks = sum(int(a["age"]) for a in lives.values() if a["type"]==species)
            return round(count*1000/ticks,2)
        births = sum(a["event"]=="birth" and a["type"]=="predator" for a in rows)
        hits = int(r["feeder_attacks"])
        good = int(r["vegetables_eaten"])-int(r["toxic_vegetables_eaten"])
        out.writerow([seed,delay,r["feeders"],r["predators"],births,hits,
                      rate("predator",hits),rate("feeder",good)])
