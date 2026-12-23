"""From repo root, supply a new directory for raw data."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
jobs = [(s,m) for s in range(501,506) for m in ("learn","explore")]


def run(job):
    seed, mode = job
    prefix = out / f"{seed}-{mode}"
    cmd = ["./build/golnn_bench","1799","100","150","100","--workers","1","--seed",str(seed),
           "--legacy-predator-birth", "--legacy-feeder-birth", "--agent-radius", "0", "--voxels","20","--brain-tier","mixed","--spread-food","--no-teachers",
           "--visual-motion","learn","--opponent-motion",mode,
           "--telemetry",str(prefix)+".csv","--agent-log",str(prefix)+".agents.csv"]
    with prefix.with_suffix(".log").open("x") as f:
        subprocess.run(cmd, stdout=f, check=True)
    print(prefix, flush=True)


with ThreadPoolExecutor(max_workers=10) as pool:
    list(pool.map(run,jobs))
