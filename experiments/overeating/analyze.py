"""Compare starting-share controls against the recent intake pilot."""
import csv
import sys
from pathlib import Path

control, trial = map(Path, sys.argv[1:])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("seed capacity feeders predators feeder_births predator_births hits feeder_cost_per_1k predator_cost_per_1k".split())
for seed in (3292227156,1101,1102):
    founders = None
    for root, capacity in ((control,0),(trial,100)):
        with (root / f"{seed}-10.csv").open() as f:
            r = next(row for row in csv.DictReader(f) if row["tick"]=="1500")
        assert int(r.get("intake_capacity",0)) == capacity
        with (root / f"{seed}-10.agents.csv").open() as f:
            rows = [a for a in csv.DictReader(f) if int(a["tick"])<=1500]
        initial = [{k:a[k] for k in ("id","type","tier","energy","x","y","z")}
                   for a in rows if a["event"]=="founder"]
        assert len(initial)==100 and (founders is None or founders==initial)
        founders = initial
        lives = {a["id"]:a for a in rows}
        assert len(lives)==100+int(r["births"])
        def cost(species):
            records = [a for a in lives.values() if a["type"]==species]
            ticks = sum(int(a["age"]) for a in records)
            return round(1000*sum(float(a.get("overload_cost",0)) for a in records)/ticks,3)
        births = sum(a["event"]=="birth" and a["type"]=="predator" for a in rows)
        out.writerow([seed,capacity,r["feeders"],r["predators"],int(r["births"])-births,
                      births,r["feeder_attacks"],cost("feeder"),cost("predator")])
