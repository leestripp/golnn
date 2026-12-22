# GameOfLifeNN handoff · 22 December 2026 · v0.11.0

**Start here next session.** Feeders now approach plants and move away from visible predators on average with teachers off. Predators close in fast enough to overwhelm whole groups. The next question is how much energy a successful encounter supplies and how often a feeder escapes. Keep the learning systems intact while measuring that.

Work on `main` in `build/`. See the [model](docs/model.md), [research plan](plan.md) and [experiment index](experiments/README.md). The release build and all ten CTest entries passed. No long unattended study is running.

## What changed

- Mixed starts balance small, medium and large brains within each species. Founders start with 90 feeders and 10 predators in the default 100-agent world. Larger brains pay additional upkeep. Initial plants are spread across the cube, then patch growth resumes.
- Delayed energy credit uses decaying traces. Feeders can observe nearby meals and remember the location and signed outcome. This supplies sensory context and food preference updates. It does not copy another agent’s actions.
- With teachers off, a learned visual response links body-local plant bearings to motion. A separate signed response uses the nearest visible opposing species. Persistent exploration varies these responses over 60-action windows. Energy outcomes train them. Both species retain angular limits, acceleration, inertia and drag.
- Predators sense their own species as neighbours and can eat only feeders and meat. Adaptive regrowth targets one beneficial plant per feeder. Toxic plants cannot suppress emergency regrowth. Predator base cost is 0.03 per tick, feeder base cost 0.02. Movement and brain surcharges are shared. GUI and benchmark histories record the settings.

## Evidence and limits

The following pilots used different simulation versions. Compare only matched arms within each study. Older scripts can overwrite archived CSVs. Use a new output directory for new studies.

- The [teaching study](experiments/teaching/README.md) was interrupted. The original [single feeder](experiments/single-feeder/README.md) struggled even with one target. In the [visual response test](experiments/sensor-motion/README.md), 19 of 20 seeds gained beneficial bites over exploration alone. Toxic bites also increased.
- The [full-world visual pilot](experiments/live-motion/README.md) averaged 1,283 beneficial bites with learning versus 653 with exploration alone at tick 1,200. Population growth affects totals. The later [opponent pilot](experiments/opponent-motion/README.md) showed movement away for feeders and toward for predators in all four learned worlds. Direction alone says little about successful escape.
- [Removing cannibalism and changing neighbour sensing](experiments/no-cannibalism/README.md) increased average feeders from 133 to 219 at tick 1,200. Predators still outnumbered them in all four pairs.
- [Nutrition and metabolism](experiments/food-metabolism/README.md) used seeds 400–403, teachers off and both responses learning. At tick 1,200 the previous model averaged 219 feeders and 354 predators. Food changes alone gave 306 and 503. Adding the higher predator basal cost gave 237 and 550. The expected reduction in predators did not appear. These short runs cannot establish coexistence.

### Last GUI observation

[Early history, seed 2816114026](experiments/food-metabolism/gui-2816114026-early.csv) ends deliberately at tick 2,200. The user added food and agents later. The exact intervention tick was not logged. Keep the later data out of comparisons. The full local file is under `~/.local/state/golnn/history/2026-12-22_12-49-32_2816114026.csv`.

| Tick | Feeders | Predators | Beneficial plants | Cumulative hits on feeders |
|---:|---:|---:|---:|---:|
| 0 | 90 | 10 | 117 | 0 |
| 1,100 | 349 | 398 | 72 | 4,317 |
| 1,300 | 128 | 789 | 105 | 8,170 |
| 1,600 | 30 | 922 | 111 | 9,586 |
| 2,200 | 6 | 950 | 110 | 9,809 |

Plants remained in the world, though individual access is unknown. Hits are repeatable contacts. The history cannot distinguish kills from other causes of death. The earlier supervised stock survival result belongs to v0.10.1.

## Next session, in order

1. **Audit energy and encounters first.** Inspect `Simulation.cpp` interaction and death handling and `Agent.cpp` consumption and reproduction. Each predator within one unit can transfer 5 per tick even when the feeder has less left. Multiple predators can hit one feeder. A dead feeder can then drop meat worth another 50 regardless of remaining reserves. Twenty uninterrupted hits drain 100 energy in roughly 0.66 seconds. Measure actual debits, credited energy after reserve limits, carcass energy, attackers per encounter, time from first hit to escape or death, and deaths by cause. Record manual spawn events.
2. **Test a finite prey energy budget first.** Define whether body tissue has a separate reserve and how it is funded. Account for it at birth and death. Cap total extraction across attackers and the carcass. Test near-zero prey energy, simultaneous attackers and scavenging. Avoid duplicate credit. Preserve next-tick reward accounting.
3. **Test digestion separately.** Consider a finite stomach that releases energy gradually. Track stored versus available energy and verify delayed credit. Then evaluate bite recovery independently. Neither mechanism is implemented. Keep a separate comparison for predator founders starting below the 130 reproduction threshold. They currently start at 150 and can reproduce before eating.
4. Freeze settings, revision, seed list, horizon, encounter definition and primary metric before running. Compare one change at a time against this tag. Start with short paired runs and an untouched visual observation. Use fresh seeds for confirmation. Report failures. Avoid scripted escape, pursuit, population quotas or changes selected solely to force survival. Defer extra sensory responses until the energy audit is complete.

## Resume locally

From the repository root, use the following commands to build, verify and watch a fresh run with the last seed. The GUI normally enables teaching, so preserve these overrides. Leave the controls untouched for a clean observation.

```sh
cmake --preset default
cmake --build build -j6
ctest --test-dir build --output-on-failure
GOLNN_RENDERER=opengl GOLNN_SEED=2816114026 GOLNN_TEACHERS=off \
  GOLNN_VISUAL_MOTION=learn GOLNN_OPPONENT_MOTION=learn ./build/GameOfLifeNN/golnn
```

For a short headless baseline, use a fresh output path. The benchmark includes one warm-up tick.

```sh
out=$(mktemp -d)
./build/golnn_bench 1199 100 150 100 --workers 1 --seed 400 --brain-tier mixed \
  --spread-food --no-teachers --visual-motion learn --opponent-motion learn \
  --telemetry "$out/400.csv"
```
