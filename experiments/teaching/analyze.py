"""Validate matched histories and summarize each endpoint with equal seed weights."""
import csv
import statistics
from run import OUT, SEEDS, SCHEDULES


def percent(bites, refusals):
    if bites + refusals:
        return round(100 * bites / (bites + refusals), 3)
    return None


def analyze(seed, teacher, ramp, starts):
    path = OUT / f"{seed}-{teacher}-{ramp}.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["tick"]) for r in rows] == list(range(0, 15001, 100)), path
    assert rows[0] == starts.setdefault(seed, rows[0]), path
    log = path.with_suffix(".log").read_text().splitlines()
    settings = dict(item.split("=", 1) for item in log[0].split()[1:])
    assert (int(settings["seed"]), int(settings["teacher_ticks"]),
            int(settings["ramp_ticks"])) == (seed, teacher, ramp)
    for row in rows:
        assert float(row["energy_per_extra_neuron"]) == 0.00002
        for species in ("feeder", "predator"):
            assert sum(int(row[f"{species}_{size}"]) for size in
                       ("small", "medium", "large")) == int(row[species + "s"]), path
        assert int(row["feeders"]) + int(row["predators"]) == (
            100 + int(row["births"]) - int(row["deaths"])), path
    end = rows[-1]
    eaten, toxic, declined, refused = (int(end[k]) for k in
        ("vegetables_eaten", "toxic_vegetables_eaten", "declined", "toxic_declined"))
    result = dict(seed=seed, teacher=teacher, ramp=ramp)
    for key in ("feeders", "predators", "feeder_small", "feeder_medium", "feeder_large",
                "predator_small", "predator_medium", "predator_large", "births",
                "deaths", "predation_events", "meat_eaten"):
        result[key] = int(end[key])
    result["mean_energy"] = float(end["mean_energy"]) if result["feeders"] + result["predators"] else None
    result["beneficial_pct"] = percent(eaten - toxic, declined - refused)
    result["toxic_pct"] = percent(toxic, refused)
    result["checksum"] = log[1].split("checksum=")[1]
    return result


def save(name, rows):
    with (OUT.parent / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(data, seeds, teacher, ramp):
    group = [data[s, teacher] for s in seeds]
    result = dict(seeds=len(seeds), teacher=teacher, ramp=ramp)
    for species in ("feeders", "predators"):
        result[species + "_present"] = sum(r[species] > 0 for r in group)
        diffs = [data[s, teacher][species] - data[s, 300][species] for s in seeds]
        result[species + "_median_change"] = statistics.median(diffs)
        result[species + "_higher"] = sum(d > 0 for d in diffs)
        result[species + "_lower"] = sum(d < 0 for d in diffs)
    for key in group[0]:
        if key in ("seed", "teacher", "ramp", "checksum"):
            continue
        values = [r[key] for r in group if r[key] is not None]
        result[key] = round(statistics.mean(values), 2) if values else None
    return result


if __name__ == "__main__":
    starts = {}
    data = {(s, t): analyze(s, t, r, starts) for s in SEEDS for t, r in SCHEDULES}
    save("endpoints.csv", list(data.values()))
    save("summary.csv", [summarize(data, seeds, t, r)
                         for seeds in (SEEDS, SEEDS[1:]) for t, r in SCHEDULES])
