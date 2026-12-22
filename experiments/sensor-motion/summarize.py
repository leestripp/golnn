"""Check the paired trials and export contact counts per seed."""
from pathlib import Path
import csv
import statistics

folder = Path(__file__).resolve().parent
with (folder / "trials.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 8 * 2 * 4 * (40 + 64)
paired = {}
for r in rows:
    key = (r["seed"], r["outcome"], r["distance"], r["attempt"])
    if r["phase"] == "before" or (r["mode"] == "frozen" and r["phase"] == "after"):
        fields = tuple(r[k] for k in ("stream", "ticks", "first_contact", "eaten", "closest", "energy"))
        assert paired.setdefault(key, fields) == fields

with (folder / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["outcome", "distance", "mode", "hits", "eaten", "mean_energy", "mean_closest",
                     "mean_gain", *[f"hits_{seed}" for seed in range(42, 50)]])
    for outcome in ("beneficial", "harmful"):
        for distance in ("3", "10"):
            for mode in ("frozen", "matrix", "tied", "predictive"):
                group = [r for r in rows if r["outcome"] == outcome and r["mode"] == mode
                         and r["distance"] == distance and r["phase"] == "after"]
                assert len({(r["seed"], r["attempt"]) for r in group}) == len(group) == 128
                hits = [sum(int(r["first_contact"]) > 0 for r in group if int(r["seed"]) == seed)
                        for seed in range(42, 50)]
                writer.writerow([outcome, distance, mode, sum(hits), sum(int(r["eaten"]) for r in group),
                                 *[round(statistics.mean(float(r[k]) for r in group), 4)
                                   for k in ("energy", "closest", "gain")], *hits])

with (folder / "mixed.csv").open() as f:
    mixed = list(csv.DictReader(f))
assert len(mixed) == 16 * 2 * 2 * (80 + 32)
with (folder / "mixed-summary.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["mode", "reversed", "outcome", "hits", "eaten", "mean_energy", "mean_gain",
                     *[f"hits_{seed}" for seed in range(100, 116)]])
    for mode in ("shared", "traits"):
        for reverse in ("0", "1"):
            for outcome in ("beneficial", "harmful"):
                group = [r for r in mixed if r["phase"] == "after" and r["mode"] == mode
                         and r["reversed"] == reverse and r["outcome"] == outcome]
                assert len({(r["seed"], r["attempt"]) for r in group}) == len(group) == 256
                hits = [sum(int(r["first_contact"]) > 0 for r in group if int(r["seed"]) == seed)
                        for seed in range(100, 116)]
                writer.writerow([mode, reverse, outcome, sum(hits), sum(int(r["eaten"]) for r in group),
                                 *[round(statistics.mean(float(r[k]) for r in group), 4)
                                   for k in ("energy", "gain")], *hits])

with (folder / "lifetime.csv").open() as f:
    life = list(csv.DictReader(f))
with (folder / "probes.csv").open() as f:
    probes = list(csv.DictReader(f))
assert len(life) == 80 and len(probes) == 2560
with (folder / "lifetime-summary.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["mode", "survived", "mean_beneficial", "mean_harmful", "mean_energy",
                     "beneficial_hits", "harmful_hits", "seeds_more_good", "seeds_more_bad"])
    for mode in ("frozen", "exploration", "shared", "traits"):
        group = [r for r in life if r["mode"] == mode]
        hits = [[sum(int(r["first_contact"]) > 0 for r in probes if r["mode"] == mode
                     and r["outcome"] == outcome and int(r["seed"]) == seed)
                 for seed in range(200, 220)] for outcome in ("beneficial", "harmful")]
        writer.writerow([mode, sum(int(r["ticks"]) == 2400 for r in group),
                         *[round(statistics.mean(float(r[k]) for r in group), 2)
                           for k in ("beneficial", "harmful", "energy")],
                         *map(sum, hits), sum(a > b for a,b in zip(*hits)), sum(a < b for a,b in zip(*hits))])
controls = {r["seed"]: int(r["beneficial"]) for r in life if r["mode"] == "exploration"}
print("Paired change in beneficial bites:", [int(r["beneficial"]) - controls[r["seed"]]
                                            for r in life if r["mode"] == "traits"])
