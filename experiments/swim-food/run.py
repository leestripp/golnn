"""Run from repository root. Supply a fresh output directory."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
seeds = range(1101,1104)


def run(job):
    seed, arm = job
    nutrients = arm if isinstance(arm, int) else 8000
    prefix = out / f"{seed}-{arm}"
    if isinstance(arm, int):
        arm = "combined"
    capacity = arm in ("capacity", "supply", "combined")
    growth = arm in ("growth", "supply", "combined")
    flags = ["--nutrients", str(nutrients), "--max-food", "2000" if capacity else "1000",
             "--growth", ".044" if growth else ".040", "--plant-warmup", "750"]
    if arm in ("swim", "combined"):
        flags.append("--swim-cost")
    cmd = ["./build/golnn_bench", "999", "100", "300", "100", "--workers", "1", "--seed", str(seed),
           "--voxels", "20", "--brain-tier", "mixed", "--spread-food", "--no-teachers",
           "--visual-motion", "learn", "--opponent-motion", "learn", *flags,
           "--telemetry", str(prefix)+".csv", "--agent-log", str(prefix)+".agents.csv"]
    with Path(str(prefix)+".log").open("x") as f:
        subprocess.run(cmd, stdout=f, check=True)
    print(prefix, flush=True)


with ThreadPoolExecutor(max_workers=10) as pool:
    list(pool.map(run, [(seed, arm) for seed in seeds for arm in ("control", "growth", "capacity", "supply", "swim", "combined", 10000, 12000)]))
