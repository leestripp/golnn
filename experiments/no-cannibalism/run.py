"""Run the predator diet pilot from the repository root."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

folder = Path(__file__).resolve().parent
jobs = [(seed, mode) for seed in range(400, 404) for mode in ("learn",)]


def run(job):
    seed, mode = job
    path = folder / f"{seed}-{mode}.csv"
    subprocess.run(["./build/golnn_bench", "1199", "100", "150", "100", "--workers", "1",
                    "--seed", str(seed), "--brain-tier", "mixed", "--spread-food", "--no-teachers",
                    "--visual-motion", "learn", "--opponent-motion", mode, "--telemetry", str(path)], check=True, stdout=subprocess.DEVNULL)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["tick"]) for r in rows] == list(range(0, 1201, 100))
    for r in rows:
        assert r["opponent_motion"] == mode
        assert int(r["feeder_attacks"]) + int(r["cannibal_attacks"]) == int(r["predation_events"])
        assert int(r["feeders"]) + int(r["predators"]) == 100 + int(r["births"]) - int(r["deaths"])
    print(seed, mode, "complete", flush=True)
    return rows


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as pool:
        runs = dict(zip(jobs, pool.map(run, jobs)))
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "mode", "beneficial", "toxic", "feeders", "predators", "births", "mean_energy",
                         "feeder_attacks", "cannibal_attacks", "feeder_weight", "predator_weight",
                         "feeder_toward", "predator_toward"])
        for (seed, mode), rows in runs.items():
            with (folder.parent / "opponent-motion" / f"{seed}-learn.csv").open() as original:
                assert rows[0] == next(csv.DictReader(original))
            assert all(int(row["cannibal_attacks"]) == 0 for row in rows)
            r = rows[-1]
            toxic = int(r["toxic_vegetables_eaten"])
            writer.writerow([seed, mode, int(r["vegetables_eaten"]) - toxic, toxic, r["feeders"],
                             r["predators"], r["births"], r["mean_energy"],
                             r["feeder_attacks"], r["cannibal_attacks"], r["feeder_opponent_weight"],
                             r["predator_opponent_weight"],
                             *[round(float(r[p+"_projected_distance"])/int(r[p+"_sightings"]), 6)
                               if int(r[p+"_sightings"]) else None for p in ("feeder", "predator")]])
