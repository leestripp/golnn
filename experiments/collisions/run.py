"""Run from repository root. Supply a fresh output directory."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
seeds = range(901,904)


def run(job):
    seed, arm = job
    prefix = out / f"{seed}-{arm}"
    flags = ["--agent-radius", "0" if arm == "off" else "0.45", "--plant-warmup", "750"]
    cmd = ["./build/golnn_bench", "799", "100", "300", "100", "--workers", "1", "--seed", str(seed),
           "--voxels", "20", "--brain-tier", "mixed", "--spread-food", "--no-teachers",
           "--visual-motion", "learn", "--opponent-motion", "learn", *flags,
           "--telemetry", str(prefix)+".csv", "--agent-log", str(prefix)+".agents.csv"]
    with Path(str(prefix)+".log").open("x") as f:
        subprocess.run(cmd, stdout=f, check=True)
    print(prefix, flush=True)


with ThreadPoolExecutor(max_workers=9) as pool:
    list(pool.map(run, [(seed, arm) for seed in seeds for arm in ("off", "on")]))
