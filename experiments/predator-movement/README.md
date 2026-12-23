# Predator movement cost pilot

Frozen before running on the local collision and surplus-birth model based
on v0.11.0. Seeds 1001–1003, one worker, 1500 ticks including warmup, 100
mixed agents, 300 spread plants, 100-unit cube, 20 cells per axis, 750
plant-only ticks, collision radius 0.45, baseline mutation, teachers off,
both learned motion responses active. Same speed, acceleration, drag,
basal costs and 5-unit attacks. Feeders pay 0.02 per unit. Compare predator
rates 0.02, 0.04 and 0.08. These are sensitivity tests in arbitrary units.
[Scantlebury et al.](https://repository.up.ac.za/bitstream/2263/49244/1/Scantlebury_Flexible_2014.pdf)
motivates measuring total travel alongside attacks, not a species ratio.

Expect fewer predator births at 4x vs 1x in at least two of three pairs.
Report all paired differences and range, endpoint populations, hits per
1000 living predator ticks, distance per predator tick and gross intake vs
movement and maintenance costs. No tuning, significance or coexistence claims.
Reject missing rows, unmatched starts, invalid rates or inconsistent counts.

## Results

[Paired endpoints](summary.csv). Means of three worlds at tick 1,500,
including the per-world rates. Travel costs are reconstructed from rounded
individual histories, using each animal's last row, including dead animals.

| Factor | Predator births | Feeders | Predators | Hits per 1,000 predator ticks | Distance per tick | Movement | Basal | Neural | Gross intake |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1× | 193.3 | 386.0 | 203.3 | 66.65 | 0.1871 | 267 | 2119 | 204 | 31795 |
| 2× | 169.0 | 403.0 | 179.0 | 62.68 | 0.1796 | 480 | 2009 | 209 | 28578 |
| 4× | 196.7 | 378.7 | 206.7 | 66.35 | 0.1736 | 1006 | 2153 | 199 | 32647 |

The primary prediction failed. Birth differences at 4× versus 1× were
+27, −70 and +53 (range −70 to +53). At 2× they were −29, −67 and +23
(range −67 to +23). At 2× hits per predator tick fell in all three pairs.
Even at 4× the mean movement bill was only about 3.1% of mean gross intake.
Gross includes calories later discarded or committed to reproduction.
No default change. The horizon precedes collapse in some previous runs.

For reproduction from the repository root, run
`python3 experiments/predator-movement/run.py NEW_DIRECTORY` followed by
`python3 experiments/predator-movement/analyze.py NEW_DIRECTORY`.
