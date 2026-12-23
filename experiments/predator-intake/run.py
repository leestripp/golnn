"""Run from repository root. Supply a fresh output directory."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
seeds = range(701,704)


def run(job):
    seed, arm = job
    prefix = out / f"{seed}-{arm}"
    flags = ["--legacy-predator-birth"] if arm == "legacy" else ["--hit-gain", arm]
    cmd = ["./build/golnn_bench", "1199", "100", "150", "100", "--workers", "1", "--seed", str(seed),
           "--legacy-feeder-birth", "--agent-radius", "0", "--voxels", "20", "--brain-tier", "mixed", "--spread-food", "--no-teachers",
           "--visual-motion", "learn", "--opponent-motion", "learn", *flags,
           "--telemetry", str(prefix)+".csv", "--agent-log", str(prefix)+".agents.csv"]
    with Path(str(prefix)+".log").open("x") as f:
        subprocess.run(cmd, stdout=f, check=True)
    print(prefix, flush=True)


with ThreadPoolExecutor(max_workers=9) as pool:
    for arms in (("legacy","5"), ("2.5","1","0")):
        list(pool.map(run, [(seed, arm) for seed in seeds for arm in arms]))
