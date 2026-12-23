"""Reconstruct predator costs using the last record for each unique life."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("seed multiplier births feeders predators hits predator_ticks hits_per_1000 distance_per_tick propulsion basal neural gross_intake".split())
for seed in range(1001,1004):
    start = None
    for multiplier in (1,2,4):
        def read(suffix):
            with (root / f"{seed}-{multiplier}{suffix}.csv").open() as f:
                return list(csv.DictReader(f))
        rows = read("")
        agents = read(".agents")
        initial = [a for a in agents if a["event"]=="founder"]
        assert len(initial)==100 and (start is None or start==initial)
        start = initial
        assert [int(r["tick"]) for r in rows] == list(range(0,1501,100))
        assert all(float(r["predator_movement_multiplier"])==multiplier
                   and float(r["movement_energy_cost_per_unit"])==.02 for r in rows)
        last = rows[-1]
        assert int(last["births"]) == sum(a["event"]=="birth" for a in agents)
        final = {a["id"]:a for a in agents}
        assert len(final)==100+int(last["births"])
        for species in ("predator","feeder"):
            assert sum(a["event"]=="sample" and a["tick"]=="1500" and a["type"]==species
                       for a in final.values())==int(last[species+"s"])
        pred = [a for a in final.values() if a["type"]=="predator"]
        ticks = sum(int(a["age"]) for a in pred)
        hits = sum(int(a["hits"]) for a in pred)
        assert hits==int(last["feeder_attacks"])
        distance = sum(float(a["travel"]) for a in pred)
        brain = sum(int(a["age"])*{"small":0,"medium":108,"large":244}[a["tier"]]
                    for a in pred)*float(last["energy_per_extra_neuron"])
        gross = float(last["hit_intake"])+float(last["meat_intake"])
        out.writerow([seed,multiplier,len(pred)-10,last["feeders"],last["predators"],hits,ticks,
                      round(hits*1000/ticks,3),round(distance/ticks,5),round(distance*.02*multiplier,2),
                      round(ticks*float(last["predator_basal_cost"]),2),round(brain,2),gross])
