"""Validate raw trajectories and print paired endpoints to stdout."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow("seed birth_mode hit_gain predator_births first_birth feeders predators hits meat hit_intake meat_intake banked".split())
for seed in range(701,704):
    founders = None
    for arm in ("legacy","5","2.5","1","0"):
        def read(suffix):
            with (root / f"{seed}-{arm}{suffix}.csv").open() as file:
                return list(csv.DictReader(file))
        legacy = arm == "legacy"
        gain = 5 if legacy else float(arm)
        rows = read("")
        agents = read(".agents")
        initial = [a for a in agents if a["event"] == "founder"]
        assert len(initial) == 100 and (founders is None or founders == initial)
        founders = initial
        assert [int(r["tick"]) for r in rows] == list(range(0,1201,100))
        births = [a for a in agents if a["event"] == "birth"]
        pred = [a for a in births if a["type"] == "predator"]
        assert len(births) == int(rows[-1]["births"])
        assert len({a["id"] for a in births}) == len(births)
        if not legacy:
            assert all(float(a["energy"])==65 and float(a["offspring_reserve"])==0 for a in pred)
        for r in rows:
            assert r["predator_birth"] == ("legacy" if legacy else "surplus")
            assert float(r["predator_hit_gain"]) == gain
            assert float(r["hit_intake"]) == int(r["feeder_attacks"])*gain
            assert float(r["meat_intake"]) == int(r["meat_eaten"])*50
            assert int(r["feeders"])+int(r["predators"]) == 100+int(r["births"])-int(r["deaths"])
            living = [a for a in agents if a["tick"]==r["tick"] and a["event"] in ("sample","founder")]
            assert len(living) == int(r["feeders"])+int(r["predators"])
            assert abs(sum(float(a["offspring_reserve"]) for a in living)-float(r["offspring_reserve"])) < .1
        last = rows[-1]
        assert int(last["predators"]) == 10+len(pred)-sum(
            a["type"]=="predator" and a["event"] in ("age","attack","energy","plant") for a in agents)
        out.writerow([seed,last["predator_birth"],gain,len(pred),pred[0]["tick"] if pred else "",
                      *[last[k] for k in ("feeders","predators","feeder_attacks","meat_eaten",
                                          "hit_intake","meat_intake","offspring_reserve")]])
