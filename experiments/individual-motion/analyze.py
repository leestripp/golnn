"""Validate raw run directory and write summary CSV to stdout."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow("seed mode feeders predators hits travel_per_sighting founder_positive founder_hit founder_first_hit_median offspring positive_start hit_individuals hit_before_credit changes_up changes_down".split())
for seed in range(501,506):
    initial = None
    for mode in ("learn","explore"):
        def read(suffix):
            with (root / f"{seed}-{mode}{suffix}.csv").open() as f:
                return list(csv.DictReader(f))
        population = read("")
        rows = read(".agents")
        assert [int(r["tick"]) for r in population] == list(range(0,1801,100))
        founders = [r for r in rows if r["event"] == "founder"]
        assert len(founders) == 100 and (initial is None or founders == initial)
        initial = founders
        latest = {}
        for r in rows:
            key = r["id"]
            if r["event"] in ("birth","founder"):
                assert key not in latest
                if r["event"] == "birth":
                    parent = latest[r["parent"]]
                    assert parent["type"] == r["type"] and parent["tier"] == r["tier"]
                    assert int(parent["generation"])+1 == int(r["generation"])
                    assert r["weight"] == r["initial_weight"]
            else:
                assert key in latest
            latest[key] = r
        end = population[-1]
        assert len(latest) == 100 + int(end["births"])
        for species in ("predator","feeder"):
            individuals = [r for r in latest.values() if r["type"] == species]
            assert sum(int(r["hits"]) for r in individuals) == int(end["feeder_attacks"])
            assert sum(int(r["sightings"]) for r in individuals) == int(end[species+"_sightings"])
            assert sum(r["event"] == "sample" and r["tick"]=="1800" for r in individuals) == int(end[species+"s"])
        pred = [r for r in latest.values() if r["type"]=="predator"]
        parents = [r for r in pred if r["parent"]=="0"]
        offspring = [r for r in pred if r["parent"]!="0"]
        hits = [r for r in pred if int(r["hits"])]
        times = [int(r["first_hit"]) for r in parents if int(r["hits"])]
        changes = [float(r["weight"])-float(r["initial_weight"]) for r in pred]
        writer.writerow([seed,mode,end["feeders"],end["predators"],end["feeder_attacks"],
            round(sum(float(r["projected"]) for r in pred)/int(end["predator_sightings"]),5),
            sum(float(r["weight"])>0 for r in parents),len(times),median(times) if times else "",
            len(offspring),sum(float(r["initial_weight"])>0 for r in offspring),len(hits),
            sum(not int(r["first_sight"]) or int(r["first_hit"]) < int(r["first_sight"])+60 for r in hits),
            sum(d>0 for d in changes),sum(d<0 for d in changes)])
