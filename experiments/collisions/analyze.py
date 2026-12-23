"""Validate paired trials and print endpoints from the run.py output directory."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow("seed arm radius corrections hits feeders predators vegetation_eaten ms_per_tick".split())
for seed in range(901,904):
    start = None
    for arm in ("off","on"):
        def read(suffix):
            with (root / f"{seed}-{arm}{suffix}.csv").open() as f:
                return list(csv.DictReader(f))
        rows = read("")
        agents = read(".agents")
        founders = [a for a in agents if a["event"]=="founder"]
        assert len(founders)==100 and (start is None or founders==start)
        start = founders
        assert [int(r["tick"]) for r in rows]==list(range(0,801,100))
        assert all(float(r["agent_radius"])==(0 if arm=="off" else .45) for r in rows)
        r = rows[-1]
        assert (int(r["contact_corrections"])>0)==(arm=="on")
        timing = (root / f"{seed}-{arm}.log").read_text().split("median_ms_per_tick=")[1].split()[0]
        writer.writerow([seed,arm,r["agent_radius"],r["contact_corrections"],r["feeder_attacks"],
                         r["feeders"],r["predators"],r["vegetables_eaten"],timing])
