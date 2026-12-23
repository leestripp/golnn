"""Write sampled populations to stdout and verify the two local GUI histories."""
import csv
from collections import Counter
from pathlib import Path
import sys

root = Path(sys.argv[1])
writer = csv.writer(sys.stdout,lineterminator="\n")
fields = ("seed tick feeders predators feeder_small feeder_medium feeder_large "
          "predator_small predator_medium predator_large feeder_opponent_weight "
          "predator_opponent_weight feeder_attacks births deaths").split()
writer.writerow(fields)
for seed, stop in ((3196691893,12081),(1482433354,10591)):
    path, = root.glob(f"*_{seed}.csv")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["tick"]) for r in rows] == [*range(0,stop,100),stop]
    assert (rows[0]["feeders"],rows[0]["predators"]) == ("90","10")
    for r in rows:
        assert int(r["seed"]) == seed
        assert all(int(r[k]) == 0 for k in ("teachers_enabled","incremental_opponent","bite_alerts","meat_eaten"))
        assert r["visual_motion"] == r["opponent_motion"] == "learn"
        assert r["thrust_cost"] == "1" and float(r["shared_endurance"]) == 1
        assert float(r["predator_movement_multiplier"]) == 1.25
        assert int(r["feeders"])+int(r["predators"]) == 100+int(r["births"])-int(r["deaths"])
        pools = ("organic","immature","dissolved","food_minerals","agent_minerals")
        assert abs(sum(float(r[k]) for k in pools)-10400)<0.02
        writer.writerow([r[k] for k in fields])
    # Descriptive landmarks after the initial expansion. Samples are 100 ticks apart.
    trough = min(rows[20:],key=lambda r:int(r["feeders"]))
    tick = int(trough["tick"])
    peak = max(rows[tick//100:],key=lambda r:int(r["feeders"]))
    with path.with_suffix(".agents.csv").open() as stream:
        lives = {a["id"]:a for a in csv.DictReader(stream)}
    assert len(lives) == 100+int(rows[-1]["births"])
    def ancestor(a):
        while int(a["birth"])>tick:
            a = lives[a["parent"]]
        return a["id"]
    lines = Counter(ancestor(a) for a in lives.values()
                    if a["type"]=="feeder" and a["event"]=="sample")
    assert sum(lines.values()) == int(rows[-1]["feeders"])
    def thrust(species):
        group = [a for a in lives.values() if a["type"]==species]
        return round(100*sum(float(a["visible_thrust_fraction"]) for a in group)
                     /sum(int(a["sightings"]) for a in group),1)
    print(seed, tick, trough["feeders"], trough["predators"], peak["tick"], peak["feeders"],
          len(lines), lines.most_common(1), thrust("feeder"), thrust("predator"), file=sys.stderr)
