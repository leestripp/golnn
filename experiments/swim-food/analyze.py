"""Read matching raw histories from run.py and plants.sh."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


out.writerow("seed arm nutrients grown_after_start start_plants mean_good full_samples bites bites_per_1k hits hits_per_1k feeder_cost_per_tick predator_cost_per_tick feeders predators".split())
for seed in range(1101,1104):
    start = None
    for arm in ("control","capacity","growth","supply","swim","combined","10000","12000"):
        name = f"{seed}-{arm}"
        rows = read(name)
        assert [int(r["tick"]) for r in rows] == list(range(0,1001,100))
        agents = read(name+".agents")
        initial = [a for a in agents if a["event"]=="founder"]
        assert len(initial)==100 and (start is None or start==initial)
        start = initial
        last = rows[-1]
        final = {a["id"]:a for a in agents}
        assert len(final)==100+int(last["births"])
        def rate(species, count):
            lives = [a for a in final.values() if a["type"]==species]
            ticks = sum(int(a["age"]) for a in lives)
            return round(1000*count/ticks,2), round(sum(float(a["propulsion"]) for a in lives)/ticks,5)
        bites = int(last["vegetables_eaten"])-int(last["toxic_vegetables_eaten"])
        hits = int(last["feeder_attacks"])
        br, fc = rate("feeder", bites)
        hr, pc = rate("predator", hits)
        good = [int(r["vegetables"])-int(r["toxic_vegetables"]) for r in rows]
        full = sum(int(r["vegetables"])+int(r["meat"])==int(r["max_food"]) for r in rows)
        out.writerow([seed,arm,last["initial_nutrients"],int(last["grown"])-int(rows[0]["grown"]),rows[0]["vegetables"],round(sum(good)/len(rows)),full,bites,br,hits,hr,fc,pc,last["feeders"],last["predators"]])
