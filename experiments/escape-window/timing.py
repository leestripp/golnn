"""Describe first recorded sighting and hit in an individual GUI history."""
import csv
from statistics import median
import sys

with open(sys.argv[1]) as stream:
    lives = {a["id"]:a for a in csv.DictReader(stream)}
for species in ("feeder", "predator"):
    gaps = [int(a["first_hit"])-int(a["first_sight"]) for a in lives.values()
            if a["type"]==species and int(a["first_hit"]) and int(a["first_sight"])]
    print(species, len(gaps), "median ticks", median(gaps), "within 60", sum(0<=n<60 for n in gaps))
deaths = [a for a in lives.values() if a["type"]=="feeder" and a["event"]=="attack"]
for key in ("first_sight","first_hit"):
    times = [int(a["tick"])-int(a[key]) for a in deaths if int(a[key])]
    print(key, len(times), "median to death", median(times), "within 60", sum(0<=n<60 for n in times))
