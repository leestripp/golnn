# GameOfLifeNN handoff · 23 December 2026

**Next session, test the 1,000-agent ceiling.** Three untouched runs and one manually disturbed run ended with both species alive. The disturbed run finished near an even split while the tank was almost continuously full. We still need to find out whether resources alone would limit the population below a higher ceiling.

[Run guide](Readme.md) · [Voxel controls](docs/voxel-world.md) · [Model](docs/model.md) · [Experiment index](experiments/README.md) · [Plan](plan.md)

## Resume on main

Build with `cmake --preset default && cmake --build --preset default -j6`, verify with `ctest --test-dir build --output-on-failure`, then run `./tools/voxel_tank.sh`. Accept launcher defaults and enter a seed. The launcher suggests 42. Launching the binary alone uses legacy settings.

- Use 100 mixed founders (90 feeders, 10 predators), 300 spread plants and 750 plant-only warmup ticks in a 100-unit cube. The 20³ grid advances every 30 ticks. Use 10,000 nutrients, growth 0.044 and 2,000 food slots.
- Keep teachers off, both visual and opponent motion on learn, 60-tick opponent windows, baseline response inheritance, alerts off and incremental opponent updates off. The [alert test](experiments/bite-alert/README.md) increased hit rates on every seed when combined with incremental updates.
- Both species pay for active thrust. The predator multiplier is 1.25. Shared endurance is 1, intake capacity 100, basal costs 0.02 and 0.03. Keep contacts, five-energy hits, surplus births and mineral recycling. No attack cooldown, breeding cutoff or edible death drops.
- Save both population and individual histories under the XDG state directory. Keep interventions separate from untouched observations. Histories cannot restore neural states.

## First two untouched runs

| Seed | Low point | Subsequent peak | Final feeders / predators |
|---|---|---|---|
| 3196691893 | 31 at 4,500 | 477 at 9,400 | 350 / 491 at 12,081 |
| 1482433354 | 31 at 4,600 | 443 at 8,300 | 348 / 436 at 10,591 |

Use the [archived measurements and replay instructions](experiments/recovery/README.md) to compare at tick 10,500. Nine and eleven feeder ancestors at the low points respectively account for the final populations. Small brains disappeared in the first run and persisted in both species in the second. Avoid ranking tiers based on these observations.

## Tonight’s follow-up

- **Untouched, seed 2190750111.** With teacher code commented out, feeders fell to a sampled low of 44 at tick 4,300. At tick 14,316 there were 361 feeders and 420 predators.
- **Stress test, seed 1155205962.** The operator repeatedly added agents and food clumps, then left the tank alone. Population accounting implies 270 added agents. The history lacks exact intervention times and food quantities. Replaying the seed alone will produce a different experiment.

| Tick | Feeders | Predators |
|---:|---:|---:|
| 4,500 | 42 | 773 |
| 5,100 | 19 | 723 |
| 9,700 | 954 | 46 |
| 17,000 | 574 | 426 |
| 20,075 | 480 | 520 |

Across the last 21 samples (ticks 18,100–20,075), feeders ranged from 464 to 493 and predators from 507 to 536. Combined counts stayed at 998–1,000. The narrow range is encouraging, but the cap constrains reproduction. These observations cannot establish a natural carrying capacity or guarantee recovery.

Local records are in `~/.local/state/golnn/history/` under the seed suffixes. The blue feeder and yellow predator graph is at `build/plot1155205962/population.svg`. Save a copy before deleting the build directory.

## First experiment tomorrow · proposed, pending

1. Keep the 1,000-agent default as the control. Expose `SimulationConfig::max_agents` in the GUI launcher and headless runner, record it in history and verify the limit on births and manual spawns. Keep the founder count at 100.
2. Compare ceilings of 1,000 and 2,000 with identical settings above, including the 2,000 food slots. Reserve 5,000 for a follow-up after checking memory and tick time. Change no learning, energy or reproduction rules.
3. Before running, freeze fresh paired seeds, a common endpoint of 25,000 ticks and a final 5,000-tick analysis window. Leave all worlds untouched. Save each history separately, including extinctions.
4. Plot both species and the total. Compare time near the cap (at least 99%), births, deaths, plant stocks and nutrients. If populations track the ceiling, the limit still matters. A sustained plateau below the higher ceiling across seeds would support resource limitation. Check food saturation and ongoing trends before drawing conclusions.

## Later questions

1. Freeze fresh seeds and a common endpoint before a longer paired comparison of equal versus 1.25× propulsion pricing. Record extinctions, recovery frequency and time below low population thresholds. Include failures.
2. Measure escape directly using the same predator and feeder IDs across contact, separation and recapture. Current sighting metrics include any visible opponent.
3. Separate within-life steering changes from inheritance and differential survival. The [credit audit](experiments/opponent-credit/README.md) used earlier movement costs. Repeat it before applying its estimates to the shared-endurance tank.
4. Audit final strikes on prey with less than five energy remaining. Keep this independent of the current comparison.

The earlier v0.11.0 handoff remains in Git history. Archived pilots describe their own mechanics, including the rejected attack cooldown.

## Verification and working tree

The clean Release build and all ten CTest suites passed. The 1,500-tick replay of seed 3196691893 matched the earlier teacher-free agent log byte for byte and produced the same checksum. Teacher supervision is preserved in comments. Autonomous energy learning and observation remain active.

At handoff, teacher retirement edits are local on `main` above `4f5a7f3`. Check Git status before continuing. The earlier cppcheck run reported potential uncaught exceptions in the sensor and single-feeder benchmarks and generated Wayland header cast warnings. It has not been repeated for these edits.
