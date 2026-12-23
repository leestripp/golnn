"""Check matched founders and compute cumulative outcomes through tick 1500."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("seed arm alert_ticks alerted_feeders feeders predators feeder_projection predator_projection hits_per_1k_feeder_ticks attack_deaths hits feeder_ticks".split())
for seed in (3123418581,1101,1102):
    founders = None
    for arm in ("control","credit","alerts","both"):
        prefix = root / f"{seed}-{arm}"
        with prefix.with_suffix(".csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["tick"]) for r in rows] == list(range(0,1501,100))
        r = rows[-1]
        assert (int(r["feeder_window"]),int(r["predator_window"])) == (60,60)
        assert int(r["incremental_opponent"]) == (arm in ("credit","both"))
        assert int(r["bite_alerts"]) == (arm in ("alerts","both"))
        with prefix.with_suffix(".agents.csv").open() as f:
            agents = list(csv.DictReader(f))
        initial = [a for a in agents if a["event"]=="founder"]
        assert len(initial)==100 and (founders is None or founders==initial)
        founders = initial
        lives = {a["id"]:a for a in agents}
        assert len(lives)==100+int(r["births"])
        feeders = [a for a in lives.values() if a["type"]=="feeder"]
        ticks = sum(int(a["age"]) for a in feeders)
        hits = int(r["feeder_attacks"])
        assert sum(int(a["hits"]) for a in feeders)==hits
        deaths = sum(a["event"]=="attack" for a in feeders)
        def progress(species):
            return round(float(r[species+"_projected_distance"])/int(r[species+"_sightings"]),5)
        alerts = [int(a["alert_ticks"]) for a in feeders]
        assert (sum(alerts)>0) == (arm in ("alerts","both"))
        assert all(int(a["alert_ticks"])==0 for a in lives.values() if a["type"]=="predator")
        out.writerow([seed,arm,sum(alerts),sum(n>0 for n in alerts),r["feeders"],r["predators"],progress("feeder"),
                      progress("predator"),round(1000*hits/ticks,3),deaths,hits,ticks])
