# GoLNN · 60,000 ticks in the voxel tank

Both populations survived to the planned endpoint. Feeders fell to 28 at tick 4,490 and recovered to 514 by tick 60,000. At the end there were also 714 predators and 1,244 plants, including toxic varieties.

## How we measured the swings

Before the replay we chose three equal periods and required the range of **both** populations to narrow in each successive period. The range is the highest count minus the lowest count within the period. We used every tick after initialization, including the early population surge.

| Ticks | Feeders | Range | Predators | Range |
|---|---:|---:|---:|---:|
| 1–20,000 | 28–1,098 | 1,070 | 10–1,043 | 1,033 |
| 20,001–40,000 | 419–589 | 170 | 595–782 | 187 |
| 40,001–60,000 | 430–579 | 149 | 607–769 | 162 |

The ranges met that criterion. Most of the change happened after the first period. The populations still moved appreciably. Between the two halves of the final period, mean feeder counts fell from 515.41 to 492.65 and mean predator counts rose from 683.03 to 705.84. Plant ranges widened from 495 to 535 in the last two periods.

One seed cannot establish permanent equilibrium, general survival odds or the cause of recovery. This replay extends a known trajectory. It is not an independent replication. A future test should use previously unseen seeds, keep the same endpoint and include extinctions.

## Setup and checks

Use revision `8b8332a` or the identical simulation code in v0.12.0. After [building](../Readme.md#build-and-run), launch `./tools/voxel_tank.sh`, choose seed `512652399` and otherwise accept the [voxel defaults](../docs/voxel-world.md). Leave the tank untouched.

- The headless replay used eight workers and mixed brains. The 100-unit cube had 20 cells per axis, 10,000 initial nutrients, growth 0.044 and 300 initial plants. After 750 plant-only ticks, 90 feeders and 10 predators started among 559 plants.
- Both motion responses learned without teachers. Active thrust, shared endurance 1, predator multiplier 1.25 and intake capacity 100 were enabled.
- We replayed from tick zero. Population and event counts matched all 120 original checkpoints through tick 11,872. Automatic memory budgets vary by machine. Here the agent guard was 10,718, the combined population peaked at 1,358 and no births or spawns were blocked.
- Individual records reconciled with both species at every tick. The 100 founders plus 33,091 births minus 31,963 deaths account for all 1,228 survivors.
- The GUI samples every 100 ticks and at shutdown. To reproduce the exact ranges, record the counts after every simulation tick. The film uses saved poses from the first and last 2,400 ticks with a time-compressed graph between them. Raw captures and media stay outside Git.
