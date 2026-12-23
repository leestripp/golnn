"""Run from repository root. Supply a fresh output directory."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
seeds = range(801,804)


def run(job):
    seed, arm = job
    prefix = out / f"{seed}-{arm}"
    flags = ["--legacy-feeder-birth"] if arm == "legacy" else []
    cmd = ["./build/golnn_bench", "1199", "100", "150", "100", "--workers", "1", "--seed", str(seed),
           "--agent-radius", "0", "--voxels", "20", "--brain-tier", "mixed", "--spread-food", "--no-teachers",
           "--visual-motion", "learn", "--opponent-motion", "learn", *flags,
           "--telemetry", str(prefix)+".csv", "--agent-log", str(prefix)+".agents.csv"]
    with Path(str(prefix)+".log").open("x") as f:
        subprocess.run(cmd, stdout=f, check=True)
    print(prefix, flush=True)


with ThreadPoolExecutor(max_workers=9) as pool:
    list(pool.map(run, [(seed, arm) for seed in seeds for arm in ("legacy", "surplus")]))
