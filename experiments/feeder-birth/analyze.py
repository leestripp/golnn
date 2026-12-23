"""Read the fresh run directory from run.py and print paired endpoints."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("seed feeder_birth births first_birth feeders predators eligible_births parent_deaths_100 child_deaths_100".split())
for seed in range(801,804):
    founders = None
    for mode in ("legacy","surplus"):
        def read(suffix):
            with (root / f"{seed}-{mode}{suffix}.csv").open() as f:
                return list(csv.DictReader(f))
        rows = read("")
        agents = read(".agents")
        initial = [a for a in agents if a["event"]=="founder"]
        assert len(initial)==100 and (founders is None or founders==initial)
        founders = initial
        assert [int(r["tick"]) for r in rows] == list(range(0,1201,100))
        assert all(r["feeder_birth"]==mode and r["predator_birth"]=="surplus" for r in rows)
        births = [a for a in agents if a["event"]=="birth"]
        assert len(births)==int(rows[-1]["births"])
        births = [a for a in births if a["type"]=="feeder"]
        deaths = {a["id"]:int(a["tick"]) for a in agents if a["type"]=="feeder"
                  and a["event"] in ("age","plant","energy","attack")}
        assert 90+len(births)-len(deaths)==int(rows[-1]["feeders"])
        if mode=="surplus":
            assert all(float(b["energy"])==55 and float(b["offspring_reserve"])==0 for b in births)
        eligible = [b for b in births if int(b["tick"])<=1100]
        out.writerow([seed,mode,len(births),births[0]["tick"] if births else "",
                      rows[-1]["feeders"],rows[-1]["predators"],len(eligible),
                      *[sum(deaths.get(b[k],9999)<=int(b["tick"])+100 for b in eligible)
                        for k in ("parent","id")]])
