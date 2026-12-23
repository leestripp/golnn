"""Supply one results directory, or the initial and follow-up directories."""
import csv
from pathlib import Path
import sys

shared = "--shared" in sys.argv
roots = [Path(v) for v in sys.argv[1:] if v != "--shared"]
out = csv.writer(sys.stdout,lineterminator="\n")
out.writerow("seed arm feeders predators attack_deaths hits_per_1k_feeder_ticks sightings propulsion_per_sighting available_thrust projection_per_sighting".split())
for seed in (473653754,1101,1102):
    founders = None
    arms = ("equal","premium") if shared else ("control","costs","fatigue","thrust","combined")
    for arm in arms:
        thrust = shared or arm in ("thrust","combined")
        fatigue = arm in ("fatigue","combined")
        prefix = roots[-1 if thrust else 0] / f"{seed}-{arm}"
        with prefix.with_suffix(".csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["tick"]) for r in rows] == list(range(0,1501,100))
        r = rows[-1]
        assert int(r.get("thrust_cost",0)) == thrust
        assert float(r["predator_endurance"]) == (10 if fatigue else 0)
        assert float(r["predator_basal_cost"]) == (.03 if shared or arm=="control" else .06)
        assert float(r["predator_movement_multiplier"]) == (1 if arm in ("control","equal") else 1.25 if shared else 8)
        assert float(r.get("shared_endurance",0)) == int(shared)
        with prefix.with_suffix(".agents.csv").open() as f:
            agents = list(csv.DictReader(f))
        initial = [a for a in agents if a["event"]=="founder"]
        assert len(initial)==100 and (founders is None or founders==initial)
        founders = initial
        lives = {a["id"]:a for a in agents}
        assert len(lives)==100+int(r["births"])
        feeders = [a for a in lives.values() if a["type"]=="feeder"]
        predators = [a for a in lives.values() if a["type"]=="predator"]
        ticks = sum(int(a["age"]) for a in feeders)
        hits = int(r["feeder_attacks"])
        assert sum(int(a["hits"]) for a in feeders)==hits
        deaths = sum(a["event"]=="attack" for a in feeders)
        seen = int(r["predator_sightings"])
        assert sum(int(a["sightings"]) for a in predators)==seen
        def per_seen(field):
            return round(sum(float(a[field]) for a in predators)/seen,5)
        out.writerow([seed,arm,r["feeders"],r["predators"],deaths,round(1000*hits/ticks,3),
                      seen,per_seen("visible_propulsion"),per_seen("visible_thrust_fraction"),
                      per_seen("projected")])
