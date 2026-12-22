#!/usr/bin/env python3
"""Run matched-seed GameOfLifeNN A/B experiments using only the standard library.

The variants share initial seeds and scenario sizes. End-of-run measurements
are evidence for further investigation, not proof of learned flocking or causality.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import subprocess
import sys
from pathlib import Path


VARIANTS = (
    ("baseline", ("--no-energy-learning", "--no-thermoregulation")),
    ("learning_only", ("--no-thermoregulation",)),
    ("thermoregulation_only", ("--no-energy-learning",)),
    ("combined", ()),
    ("sampled_control", ("--sample-frozen-policy", "--no-thermoregulation")),
)

METRICS = (
    "ms_per_tick",
    "final_agents",
    "feeder_small", "feeder_medium", "feeder_large",
    "predator_small", "predator_medium", "predator_large",
    "feeders",
    "predators",
    "meat",
    "births",
    "deaths",
    "vegetation_eaten",
    "toxic_vegetation_eaten",
    "food_decayed",
    "predation_events",
    "meat_eaten",
    "predator_turn_deg",
    "mean_age",
    "mean_energy",
    "nearest_feeder",
    "grouped_feeders",
    "toxic_consumption_fraction",
    "autonomy",
    "energy_reward",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", default="build/golnn_bench", help="benchmark executable")
    parser.add_argument("--ticks", type=int, default=3000)
    parser.add_argument("--agents", type=int, default=300)
    parser.add_argument("--food", type=int, default=200)
    parser.add_argument("--world", type=float, default=100.0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--brain-tier", choices=("small", "medium", "large", "mixed"), default="small")
    parser.add_argument("--seeds", type=int, default=5, help="number of matched seeds per variant")
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--toxic-probability", type=float, default=0.25)
    parser.add_argument("--food-lifetime", type=int, default=1800, help="ticks; zero disables decay")
    parser.add_argument("--one-step-credit", action="store_true", help="Use historical one-tick credit")
    parser.add_argument("--flat-metabolism", action="store_true", help="Disable extra brain upkeep")
    parser.add_argument("--propulsion-cost", type=float, default=0.02,
                        help="predator energy per accepted world unit; zero disables")
    parser.add_argument("--output", type=Path, help="optional per-run CSV output; results resume and flush per run")
    parser.add_argument("--variants", default=",".join(name for name, _ in VARIANTS if name != "sampled_control"),
                        help="comma-separated subset: baseline,learning_only,thermoregulation_only,combined,sampled_control")
    return parser.parse_args()


def run_one(args: argparse.Namespace, variant: str, flags: tuple[str, ...], seed: int) -> dict[str, float | int | str]:
    command = [
        args.bench,
        str(args.ticks),
        str(args.agents),
        str(args.food),
        str(args.world),
        "--samples", "1",
        "--seed", str(seed),
        "--workers", str(args.workers),
        "--brain-tier", args.brain_tier,
        "--toxic-probability", str(args.toxic_probability),
        "--food-lifetime", str(args.food_lifetime),
        "--propulsion-cost", str(args.propulsion_cost),
        *flags,
    ]
    print(f"RUN {variant:22s} seed={seed}", flush=True)
    if args.one_step_credit:
        command.append("--one-step-credit")
    if args.flat_metabolism:
        command.append("--flat-metabolism")
    completed = subprocess.run(command, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        print(completed.stdout, file=sys.stderr)
        print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"benchmark failed for {variant} seed {seed}")

    values: dict[str, float | int | str] = {
        "variant": variant, "seed": seed, "brain_tier": args.brain_tier,
        "propulsion_cost": args.propulsion_cost, "flat_metabolism": args.flat_metabolism,
        "one_step_credit": args.one_step_credit,
    }
    result_lines = [line for line in completed.stdout.splitlines() if line.startswith("workers=")]
    if len(result_lines) != 1:
        raise RuntimeError(f"could not parse benchmark output for {variant} seed {seed}:\n{completed.stdout}")
    for token in result_lines[0].split()[1:]:
        if "=" not in token:
            continue
        key, raw_value = token.split("=", 1)
        if key in {"feeder_small", "feeder_medium", "feeder_large",
                   "predator_small", "predator_medium", "predator_large", "sample", "final_agents", "final_food", "feeders", "predators", "vegetation",
                   "toxic_vegetation", "births", "deaths", "vegetation_eaten",
                   "toxic_vegetation_eaten", "food_decayed", "predation_events", "meat_eaten"}:
            values[key] = int(raw_value)
        elif key != "checksum":
            try:
                values[key] = float(raw_value)
            except ValueError:
                values[key] = raw_value
    eaten = float(values["vegetation_eaten"])
    values["toxic_consumption_fraction"] = (
        float(values["toxic_vegetation_eaten"]) / eaten if eaten > 0 else 0.0
    )
    return values


def mean_and_spread(rows: list[dict[str, float | int | str]], metric: str) -> tuple[float, float]:
    values = [float(row[metric]) for row in rows]
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> int:
    args = parse_args()
    if min(args.ticks, args.agents, args.food, args.workers, args.seeds) <= 0:
        raise ValueError("ticks, agents, food, workers, and seeds must be positive")
    if args.world <= 0 or not 0.0 <= args.toxic_probability <= 1.0 or args.food_lifetime < 0:
        raise ValueError("invalid world, toxic probability, or food lifetime")
    if args.propulsion_cost < 0:
        raise ValueError("propulsion cost must be non-negative")
    if not Path(args.bench).is_file():
        raise FileNotFoundError(f"benchmark not found: {args.bench}; build it first")

    requested_names = [name.strip() for name in args.variants.split(",") if name.strip()]
    known_names = {name for name, _ in VARIANTS}
    if not requested_names or len(set(requested_names)) != len(requested_names) \
            or any(name not in known_names for name in requested_names):
        raise ValueError("--variants must be a unique comma-separated subset of " + ",".join(known_names))
    selected_variants = [(name, flags) for name, flags in VARIANTS if name in requested_names]
    requested_keys = {(variant, seed) for variant, _ in selected_variants
                      for seed in range(args.seed_start, args.seed_start + args.seeds)}
    fieldnames = ["variant", "seed", "brain_tier", "propulsion_cost", "flat_metabolism", "one_step_credit", *METRICS]
    rows: list[dict[str, float | int | str]] = []
    output = None
    writer = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists() and args.output.stat().st_size > 0:
            with args.output.open(newline="") as existing:
                reader = csv.DictReader(existing)
                if reader.fieldnames != fieldnames:
                    raise ValueError(f"existing CSV has a different schema: {args.output}")
                for saved in reader:
                    key = (saved["variant"], int(saved["seed"]))
                    if key in requested_keys:
                        if saved["brain_tier"] != args.brain_tier:
                            raise ValueError("saved CSV uses a different brain tier")
                        if saved["one_step_credit"] != str(args.one_step_credit):
                            raise ValueError("saved CSV uses different credit settings")
                        if saved["flat_metabolism"] != str(args.flat_metabolism):
                            raise ValueError("saved CSV uses different brain upkeep settings")
                        if float(saved["propulsion_cost"]) != args.propulsion_cost:
                            raise ValueError("saved CSV uses different propulsion settings")
                        saved["seed"] = int(saved["seed"])
                        rows.append(saved)
        # Append and flush after every run so an interrupted experiment is resumable.
        output = args.output.open("a", newline="")
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        if args.output.stat().st_size == 0:
            writer.writeheader()
            output.flush()

    try:
        for variant, flags in selected_variants:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                if any(row["variant"] == variant and int(row["seed"]) == seed for row in rows):
                    print(f"SKIP {variant:22s} seed={seed} (saved)", flush=True)
                    continue
                row = run_one(args, variant, flags, seed)
                rows.append(row)
                if writer is not None and output is not None:
                    writer.writerow(row)
                    output.flush()
    finally:
        if output is not None:
            output.close()
    if args.output:
        print(f"Saved {len(rows)} matched runs to {args.output}")

    print("\nMatched-seed means ± sample standard deviation (end-of-run values)")
    print("Cohesion distances are world units; grouped/toxic fractions are percentages.")
    for variant, _ in selected_variants:
        variant_rows = [row for row in rows if row["variant"] == variant]
        nearest, nearest_sd = mean_and_spread(variant_rows, "nearest_feeder")
        grouped, grouped_sd = mean_and_spread(variant_rows, "grouped_feeders")
        age, age_sd = mean_and_spread(variant_rows, "mean_age")
        energy, energy_sd = mean_and_spread(variant_rows, "mean_energy")
        agents, agents_sd = mean_and_spread(variant_rows, "final_agents")
        predators, predators_sd = mean_and_spread(variant_rows, "predators")
        toxic, toxic_sd = mean_and_spread(variant_rows, "toxic_consumption_fraction")
        spoiled, spoiled_sd = mean_and_spread(variant_rows, "food_decayed")
        predation, predation_sd = mean_and_spread(variant_rows, "predation_events")
        meat, meat_sd = mean_and_spread(variant_rows, "meat_eaten")
        turn, turn_sd = mean_and_spread(variant_rows, "predator_turn_deg")
        print(
            f"\n{variant} (n={len(variant_rows)})\n"
            f"  nearest={nearest:.3f}±{nearest_sd:.3f}  grouped={grouped * 100:.2f}±{grouped_sd * 100:.2f}%\n"
            f"  mean_age={age:.1f}±{age_sd:.1f}  mean_energy={energy:.2f}±{energy_sd:.2f}  "
            f"agents={agents:.1f}±{agents_sd:.1f}  predators={predators:.1f}±{predators_sd:.1f}\n"
            f"  toxic_consumption={toxic * 100:.2f}±{toxic_sd * 100:.2f}%  "
            f"spoiled={spoiled:.1f}±{spoiled_sd:.1f}\n"
            f"  predation_events={predation:.1f}±{predation_sd:.1f}  "
            f"meat_eaten={meat:.1f}±{meat_sd:.1f}  "
            f"predator_turn_deg={turn:.2f}±{turn_sd:.2f}"
        )
    print("\nCompare effect sizes across more seeds before claiming learned grouping or food avoidance.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
