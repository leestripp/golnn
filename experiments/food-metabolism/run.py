"""Run from the repository root after building golnn_bench."""
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

folder = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def run(job):
    seed, mode = job
    old = read(folder.parent / "no-cannibalism" / f"{seed}-learn.csv")
    rows = old
    if mode != "previous":
        path = folder / f"{seed}-{mode}.csv"
        flags = ["--equal-basal-cost"] if mode == "food" else []
        subprocess.run(["./build/golnn_bench", "1199", "100", "150", "100", "--workers", "1",
                        "--seed", str(seed), "--brain-tier", "mixed", "--spread-food", "--no-teachers",
                        "--visual-motion", "learn", "--opponent-motion", "learn", *flags,
                        "--telemetry", str(path)], check=True, stdout=subprocess.DEVNULL)
        rows = read(path)
        assert all(rows[0][k] == v for k, v in old[0].items())
    assert [int(r["tick"]) for r in rows] == list(range(0, 1201, 100))
    for r in rows:
        if mode != "previous":
            assert float(r["target_beneficial_plants_per_feeder"]) == 1
            assert float(r["predator_basal_cost"]) == (0.02 if mode == "food" else 0.03)
        assert int(r["cannibal_attacks"]) == 0
        assert int(r["feeders"]) + int(r["predators"]) == 100 + int(r["births"]) - int(r["deaths"])
    r = rows[-1]
    return seed, mode, int(r["vegetables"]) - int(r["toxic_vegetables"]), r["feeders"], r["predators"], r["feeder_attacks"]


if __name__ == "__main__":
    jobs = [(s, m) for s in range(400, 404) for m in ("previous", "food", "both")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, jobs))
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "mode", "beneficial_plants", "feeders", "predators", "feeder_attacks"])
        writer.writerows(results)
