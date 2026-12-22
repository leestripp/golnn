"""Run the paired full-world visual motion pilot from the repository root."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

folder = Path(__file__).resolve().parent
jobs = [(seed, mode) for seed in range(300, 304) for mode in ("off", "explore", "learn")]


def run(job):
    seed, mode = job
    path = folder / f"{seed}-{mode}.csv"
    subprocess.run(["./build/golnn_bench", "1199", "100", "150", "100", "--workers", "1",
                    "--seed", str(seed), "--brain-tier", "mixed", "--spread-food", "--no-teachers", "--instant-translation",
                    "--visual-motion", mode, "--telemetry", str(path)], check=True, stdout=subprocess.DEVNULL)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["tick"]) for r in rows] == list(range(0, 1201, 100))
    for r in rows:
        assert r["visual_motion"] == mode
        assert int(r["feeders"]) + int(r["predators"]) == 100 + int(r["births"]) - int(r["deaths"])
    print(seed, mode, "complete", flush=True)
    return rows


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as pool:
        runs = dict(zip(jobs, pool.map(run, jobs)))
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "mode", "beneficial", "toxic", "feeders", "predators", "births", "mean_energy"])
        for (seed, mode), rows in runs.items():
            assert all(v == runs[seed, "off"][0][k] for k, v in rows[0].items() if k != "visual_motion")
            r = rows[-1]
            toxic = int(r["toxic_vegetables_eaten"])
            writer.writerow([seed, mode, int(r["vegetables_eaten"]) - toxic, toxic, r["feeders"],
                             r["predators"], r["births"], r["mean_energy"]])
