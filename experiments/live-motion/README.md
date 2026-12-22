# Full ecosystem transfer pilot

Protocol fixed before running. Use fresh seeds 300–303 in three paired arms (off, explore, learn), 1,200 ticks including warm-up, one worker, mixed 100 agents, spread 150 plants, 100-unit world, default energy, regrowth, reproduction, neighbours, both neural policies active and teachers off. Only the feeder visual projection differs. Use seed 4101106989 separately in the GUI for observation. Primary measure is cumulative beneficial meals under learning versus the same persistent exploration alone. Also report toxic meals, population, births, mean energy and variation across seeds. This short trial cannot measure long-term persistence or individual preference in a growing population.

## Results at tick 1,200

| Mode | Beneficial bites | Toxic bites | Feeders | Predators | Births | Mean energy |
|---|---:|---:|---:|---:|---:|---:|
| off | 0.00 | 0.50 | 89.75 | 20.25 | 10.25 | 64.78 |
| explore | 652.75 | 170.75 | 441.75 | 20.50 | 398.50 | 56.20 |
| learn | 1283.25 | 273.75 | 622.00 | 21.50 | 598.00 | 56.88 |

Values are means across four worlds. [Per-seed results](summary.csv) show more beneficial bites and more feeders with learning than with exploration alone in every pair. Toxic bites increased in every pair too. Across all bites the toxic share fell from 20.7% to 17.6%. Larger populations and adaptive vegetation supply affect total bites. These figures cannot establish individual preference, long-term survival or predator learning. The exploration-only improvement over off shows that persistent variation alone contributes substantially.

Run `python3 experiments/live-motion/run.py` from the repository root after building to regenerate the CSVs. The benchmark counts its warm-up as tick one. The seed 300 learning run gave identical checksums at tick 200 with one and four workers.
