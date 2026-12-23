"""Run with the fresh directory created by run.sh."""
import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("seed predators_start tick feeders predators good_stock feeder_ticks hits_per_1k good_bites_per_1k".split())
for seed in (3292227156, 1101, 1102):
    for predators in (10, 5, 2):
        name = f"{seed}-{predators:02d}"
        with (root / (name + ".csv")).open() as f:
            rows = {int(r["tick"]): r for r in csv.DictReader(f)}
        assert int(rows[0]["predators"]) == predators
        assert int(rows[0]["feeders"]) == 100 - predators
        with (root / (name + ".agents.csv")).open() as f:
            agents = list(csv.DictReader(f))
        for tick in (1500, 2500):
            r = rows[tick]
            lives = {a["id"]: a for a in agents if int(a["tick"]) <= tick}
            assert len(lives) == 100 + int(r["births"])
            feeders = [a for a in lives.values() if a["type"] == "feeder"]
            assert sum(a["event"]=="sample" and int(a["tick"])==tick for a in feeders)==int(r["feeders"])
            ticks = sum(int(a["age"]) for a in feeders)
            hits = int(r["feeder_attacks"])
            good = int(r["vegetables_eaten"]) - int(r["toxic_vegetables_eaten"])
            stock = int(r["vegetables"]) - int(r["toxic_vegetables"])
            out.writerow([seed,predators,tick,r["feeders"],r["predators"],stock,ticks,
                          round(1000*hits/ticks,2),round(1000*good/ticks,2)])
