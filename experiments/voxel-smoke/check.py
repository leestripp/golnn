"""Run from the repository root. No archived telemetry is overwritten."""
import csv
from pathlib import Path
import subprocess
import tempfile


def tank(folder, label, flags, workers=1, agents=0):
    path = folder / (label + ".csv")
    args = ["./build/golnn_bench", "299" if agents else "3599", str(agents),
            "150" if agents else "0", "100", "--seed", "42", "--workers", str(workers),
            "--legacy-predator-birth", "--legacy-feeder-birth", "--agent-radius", "0", "--voxels", "20", "--telemetry", str(path), *flags]
    output = subprocess.check_output(args, text=True)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert int(rows[-1]["tick"]) == int(args[1]) + 1
    pools = ["dissolved", "organic", "immature", "agent_minerals", "food_minerals"]
    for row in rows:
        expected = float(row["initial_nutrients"]) + agents + int(row["initial_plants"])
        assert abs(sum(float(row[k]) for k in pools) - expected) < 0.05
    checksum = output.split("checksum=")[1].split()[0]
    print(label, rows[-1]["grown"], checksum)
    return rows, checksum


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    normal, _ = tank(root, "normal", [])
    assert int(normal[-1]["grown"]) > 0 and float(normal[-1]["organic"]) > 0
    for name, controls in [("dark", ["--light", "0"]), ("empty", ["--nutrients", "0"]),
                           ("cold", ["--bottom-temp", "0", "--surface-temp", "0"])]:
        rows, _ = tank(root, name, controls)
        assert int(rows[-1]["grown"]) == 0
    flags = ["--no-teachers", "--brain-tier", "mixed", "--spread-food",
             "--visual-motion", "learn", "--opponent-motion", "learn"]
    assert tank(root, "serial", flags, 1, 100) == tank(root, "parallel", flags, 4, 100)
