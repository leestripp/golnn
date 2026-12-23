# Two recoveries in the shared-endurance tank

> Historical environment. For the current plant patches and memory guards see the [long replay](../long-run.md).

Both teacher-free runs reached a sampled low of **31 feeders alongside
609 predators**, one sample apart. Both species were still alive when each
run was stopped. The [population history](populations.csv) includes every
100-tick sample and the final partial interval. The minima and subsequent
peaks below are sampled observations after tick 2,000.

| Observation | Seed 3196691893 | Seed 1482433354 |
|---|---:|---:|
| Tick of low point | 4,500 | 4,600 |
| Recovery peak | 477 at 9,400 | 443 at 8,300 |
| Feeders / predators at 10,500 | 397 / 412 | 345 / 430 |
| Mean feeder / predator steering weight at 10,500 | −0.640 / +0.837 | −0.590 / +0.837 |
| Final tick | 12,081 | 10,591 |
| Final feeders / predators | 350 / 491 | 348 / 436 |
| Final feeders, small / medium / large | 0 / 268 / 82 | 92 / 91 / 165 |
| Final predators, small / medium / large | 0 / 421 / 70 | 199 / 170 / 67 |
| Feeder ancestors at the low point represented at close | 9 | 11 |
| Available thrust during sightings, feeders / predators | 81.2% / 58.4% | 83.3% / 57.4% |

For the ancestor count, trace each final feeder back to the most recent
ancestor already born at the low point, counting itself if applicable.
The largest groups trace to agent 1737 (116 descendants or self) and
agent 1827 (111). Available thrust is weighted by sighting ticks across all
lives. It measures capacity, not commanded throttle or escape success.

The controls recorded 100 founders, 10,000 dissolved units and 300 imported
plants. Population changes reconcile with births and deaths at every sample.
Mineral totals remain within 0.02 of 10,400 at CSV precision. Neither run
recorded a meat meal. These checks cannot certify every GUI interaction.

The pattern is consistent with a window for avoidance to develop. Population
weights also change through inheritance and differential survival. These
observations cannot isolate the contribution of learning, identify an
optimal cost ratio or establish long-term stability. The [short paired
tests](../endurance/README.md) also include a seed with more attack deaths
at the higher price.

## Repeat and verify

Run `./tools/voxel_tank.sh` from the repository root. Accept the defaults
except for the seed above. Leave controls untouched and compare at tick
10,500. The interactive stop times differ. For a fresh headless comparison
use a new directory and include the benchmark's first untimed tick.

```sh
out=$(mktemp -d)
./build/golnn_bench 10499 100 300 100 --seed 3196691893 --brain-tier mixed \
  --spread-food --no-teachers --visual-motion learn --opponent-motion learn \
  --voxels 20 --plant-warmup 750 --growth 0.044 --nutrients 10000 \
  --max-food 2000 --intake-capacity 100 --thrust-cost --shared-endurance 1 \
  --predator-movement-multiplier 1.25 --telemetry "$out/world.csv" \
  --agent-log "$out/world.agents.csv"
```

To verify the archive from the original GUI histories, supply a directory
with exactly one population and one individual CSV per seed. Raw individual
histories remain local. From the project root run

```sh
python3 experiments/recovery/summarize.py "${XDG_STATE_HOME:-$HOME/.local/state}/golnn/history" | diff - experiments/recovery/populations.csv
```
