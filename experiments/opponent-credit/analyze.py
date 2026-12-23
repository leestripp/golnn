"""Read one-tick logs and compare them to the 60/60 escape-window histories."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import mean
import sys

root, controls = map(Path, sys.argv[1:])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(("seed species alive birth_mean current_mean sight_pct births births_before_parent_hit "
              "hits completed_hits lost_hits pending_hits unseen_hits windows hit_windows meal_only_windows "
              "both_windows delta_hit_windows delta_other_windows").split())
for seed in (3123418581,1101,1102):
    with (controls / f"{seed}-60-60.csv").open() as f:
        reference = list(csv.DictReader(f))
    with (root / f"{seed}.csv").open() as f:
        assert list(csv.DictReader(f))[::100] == reference
    previous = {}
    totals = defaultdict(Counter)
    pending = defaultdict(Counter)
    with (root / f"{seed}.agents.csv").open() as f:
        for row in csv.DictReader(f):
            uid = row["id"]
            t = totals[row["type"]]
            w = pending[uid]
            old = previous.get(uid)
            previous[uid] = row
            if old is None:
                if row["event"] == "birth":
                    t["births"] += 1
                continue
            if row["tick"] == old["tick"] and old["event"]=="birth":
                assert row["event"]=="sample" and row["age"]=="0"
                continue
            assert int(row["tick"]) == int(old["tick"])+1
            # Credit precedes this tick's action. A new window starts only on sight.
            delta = float(row["weight"]) - float(old["weight"])
            if w["ticks"] == 60:
                t["windows"] += 1
                t["completed"] += w["hits"]
                t["hit_windows"] += w["hits"]>0
                t["both"] += w["hits"]>0 and w["meals"]>0
                t["meal_only"] += w["hits"]==0 and w["meals"]>0
                t["hit_delta" if w["hits"] else "other_delta"] += delta
                w.clear()
            else:
                assert delta == 0
            seen = int(row["sightings"])-int(old["sightings"])
            hits = int(row["hits"])-int(old["hits"])
            t["seen"] += seen
            t["ticks"] += 1
            t["hits"] += hits
            if w["ticks"] or seen:
                w["ticks"] += 1
                w["hits"] += hits
                w["meals"] += int(row["meals"])-int(old["meals"])
            else:
                t["unseen"] += hits
    for child in previous.values():
        if child["parent"] != "0":
            parent = previous[child["parent"]]
            assert parent["type"] == child["type"]
            if not int(parent["first_hit"]) or int(parent["first_hit"]) > int(child["birth"]):
                totals[child["type"]]["early"] += 1
    for species,t in totals.items():
        alive = []
        for uid,r in previous.items():
            if r["type"] != species:
                continue
            if r["event"]=="sample":
                alive.append(r)
                t["pending"] += pending[uid]["hits"]
            else:
                t["lost"] += pending[uid]["hits"]
        assert t["hits"] == t["completed"]+t["lost"]+t["pending"]+t["unseen"]
        assert t["hits"] == int(reference[-1]["feeder_attacks"])
        out.writerow([seed,species,len(alive),
                      *[round(mean(float(x[k]) for x in alive),5) for k in ("initial_weight","weight")],
                      round(100*t["seen"]/t["ticks"],2),
                      *[t[k] for k in ("births","early","hits","completed","lost","pending","unseen",
                                       "windows","hit_windows","meal_only","both")],
                      round(t["hit_delta"],4),round(t["other_delta"],4)])
