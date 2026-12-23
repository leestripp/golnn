"""Supply the directory created by run.py. Emit one CSV row per world."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
output = csv.writer(sys.stdout, lineterminator="\n")
output.writerow("seed profile births weights changed abs_mean feeders predators hits travel_per_sighting beneficial toxic".split())
for seed in range(601,604):
    start = None
    for mode, limit in [("baseline", 0), ("standard", .01), ("broad", .05)]:
        def read(suffix):
            with (root / f"{seed}-{mode}{suffix}.csv").open() as f:
                return list(csv.DictReader(f))
        rows = read("")
        assert [int(r["tick"]) for r in rows] == list(range(0,1201,100))
        assert all(r["response_mutation"] == mode for r in rows)
        agents = read(".agents")
        founders = [r for r in agents if r["event"] == "founder"]
        initial = (founders, {k:v for k,v in rows[0].items() if k!="response_mutation"})
        assert len(founders)==100 and (start is None or initial == start)
        start = initial
        last = rows[-1]
        births = [r for r in agents if r["event"]=="birth"]
        assert len(births) == int(last["births"]) == len({r["id"] for r in births})
        count = changed = 0
        total = 0.
        for birth in births:
            n = 5 if birth["type"]=="feeder" else 1
            delta = abs(float(birth["opponent_delta"]))
            plant = float(birth["plant_abs_delta"])
            changes = int(birth["changed_weights"])
            assert delta <= limit+1e-7 and 0 <= plant <= (n-1)*limit+1e-7
            assert 0 <= changes <= n and delta+plant <= changes*limit+1e-6
            assert bool(changes) == bool(delta+plant)
            assert mode != "baseline" or changes == 0
            count += n
            changed += changes
            total += delta+plant
        toxic = int(last["toxic_vegetables_eaten"])
        output.writerow([seed,mode,len(births),count,changed,round(total/count,8),
                         last["feeders"],last["predators"],last["feeder_attacks"],
                         round(float(last["predator_projected_distance"])/int(last["predator_sightings"]),6),
                         int(last["vegetables_eaten"])-toxic,toxic])
