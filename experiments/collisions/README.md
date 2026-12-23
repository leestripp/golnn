# Sphere contact pilot

Frozen before runs on the local warmed voxel model based on v0.11.0.
Seeds 901–903, paired radius 0 vs 0.45 for both species, 800 ticks
including warmup tick, one worker, 100 mixed agents, 300 spread plants,
100-unit cube, voxel side 20 and plant prehistory 750 ticks, teachers off,
both motion paths learning. Default surplus births, baseline mutation,
hit gain 5. Expect fewer hits with collisions in at least two seeds.
Report paired hit differences, populations and contact corrections.
Reject mismatched founders or incomplete runs. These short trials do
not establish survival or coordinated defence. Do not retune afterwards.

## Results at tick 800

[Per-seed endpoints](summary.csv). Hits rose by 62, 5 and 23 with contact
enabled, contrary to the hypothesis. Mean feeders changed from 197 to 186
and mean predators from 24 to 26.7. These counts do not measure kills.
Average observed step times were 11.93 ms off and 11.87 ms on. The worlds
ran concurrently and populations diverged. No speedup can be inferred.

Post-hoc geometry check on individual CSV samples every 100 ticks (100–800)
found 38 pair observations closer than 0.899 units off and zero on.
The threshold allows for CSV rounding. These samples do not guarantee
perfect separation between samples or in densely packed worlds.

Run `python3 experiments/collisions/run.py NEW_DIRECTORY` from the repository
root, followed by `python3 experiments/collisions/analyze.py NEW_DIRECTORY`.
