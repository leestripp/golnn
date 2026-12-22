"""Run the fixed state teaching comparison, with one process per world."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "runs"
SEEDS = [3662930833, *range(42, 51)]
SCHEDULES = [(300, 2000), (200, 1500), (100, 750), (50, 300)]


def run(job):
    seed, (teacher, ramp) = job
    base = OUT / f"{seed}-{teacher}-{ramp}"
    command = [ROOT / "build/golnn_bench", "14999", "100", "50", "100",
               "--seed", str(seed), "--workers", "1", "--brain-tier", "mixed",
               "--teacher-ticks", str(teacher), "--ramp-ticks", str(ramp),
               "--one-step-credit", "--telemetry", base.with_suffix(".csv")]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    base.with_suffix(".log").write_text(result.stdout)
    print(base.name, "complete", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=False)
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(run, [(s, t) for s in SEEDS for t in SCHEDULES]))
