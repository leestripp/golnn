# GameOfLifeNN handoff · 23 December 2026

**Keep the shared-endurance tank as the comparison baseline.** Two teacher-free GUI worlds recovered from a sampled low of 31 feeders and 609 predators. Both species were alive at the end of both runs. This is evidence of recovery under two seeds. The roles of endurance, learning, selection and chance remain open.

[Run guide](Readme.md) · [Voxel controls](docs/voxel-world.md) · [Model](docs/model.md) · [Experiment index](experiments/README.md) · [Plan](plan.md)

## Resume on main

Build with `cmake --preset default && cmake --build --preset default -j6`, verify with `ctest --test-dir build --output-on-failure`, then run `./tools/voxel_tank.sh`. Accept launcher defaults and enter a seed. The launcher suggests 42. Launching the binary alone uses legacy settings.

- Use 100 mixed founders (90 feeders, 10 predators), 300 spread plants and 750 plant-only warmup ticks in a 100-unit cube. The 20³ grid advances every 30 ticks. Use 10,000 nutrients, growth 0.044 and 2,000 food slots.
- Keep teachers off, both visual and opponent motion on learn, 60-tick opponent windows, baseline response inheritance, alerts off and incremental opponent updates off. The [alert test](experiments/bite-alert/README.md) increased hit rates on every seed when combined with incremental updates.
- Both species pay for active thrust. The predator multiplier is 1.25. Shared endurance is 1, intake capacity 100, basal costs 0.02 and 0.03. Keep contacts, five-energy hits, surplus births and mineral recycling. No attack cooldown, breeding cutoff or edible death drops.
- Save both population and individual histories under the XDG state directory. Keep interventions separate from untouched observations. Histories cannot restore neural states.

## What repeated

| Seed | Low point | Subsequent peak | Final feeders / predators |
|---|---|---|---|
| 3196691893 | 31 at 4,500 | 477 at 9,400 | 350 / 491 at 12,081 |
| 1482433354 | 31 at 4,600 | 443 at 8,300 | 348 / 436 at 10,591 |

Use the [archived measurements and replay instructions](experiments/recovery/README.md) to compare at tick 10,500. Nine and eleven feeder ancestors at the low points respectively account for the final populations. Small brains disappeared in the first run and persisted in both species in the second. Avoid ranking tiers based on these observations.

## Next questions

1. Freeze fresh seeds and a common endpoint before a longer paired comparison of equal versus 1.25× propulsion pricing. Record extinctions, recovery frequency and time below low population thresholds. Include failures.
2. Measure escape directly using the same predator and feeder IDs across contact, separation and recapture. Current sighting metrics include any visible opponent.
3. Separate within-life steering changes from inheritance and differential survival. The [credit audit](experiments/opponent-credit/README.md) used earlier movement costs. Repeat it before applying its estimates to the shared-endurance tank.
4. Audit final strikes on prey with less than five energy remaining. Keep this independent of the current comparison.

The earlier v0.11.0 handoff remains in Git history. Archived pilots describe their own mechanics, including the rejected attack cooldown.

## Verification

Release build and all ten CTest suites passed. The cppcheck target completed
with potential uncaught exceptions in `bench/sensor_motion.cpp` and
`bench/single_feeder.cpp`, plus C-style cast warnings in the generated
Wayland viewporter header. Those files were unchanged in this update.
