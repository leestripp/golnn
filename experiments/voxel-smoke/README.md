# Engineering checks for the initial voxel model

Frozen before running against the working tree based on v0.11.0. Seed 42,
world 100, no agents or initial plants, one worker, 20 cells per axis, 8000
dissolved units, 3600 ticks including warmup. Expect some mature plants
and decomposition by the endpoint, zero mature growth under darkness,
uniform 0 C or zero nutrients. Check five-pool mass within 0.05 units
at every CSV sample (rounded fields). For a worker replay check use
100 mixed agents, 150 spread plants, teachers off, visual and opponent
learning, 300 ticks and workers 1 and 4. Require identical hashes.
This checks implementation only. No population balance inference.

## Results

Run `python3 experiments/voxel-smoke/check.py` from the repository root.
The normal tank matured 2,000 plants and lost 1,000 to spoilage. The
1,000-item cap was full at tick 3,600. Dissolved, organic and immature
pools were 4104.96, 292.16 and 2602.88. Darkness, uniform cold and no
nutrients yielded zero plants. All sampled mass checks passed. Worker
replays produced identical rows and checksum 0x51e48e55a48d1dfc.

The launcher recorded 12 cells per axis, interval 5, 400 nutrient units,
24 plants and no agents in an auto-closed GUI check. In legacy mode, all
13 rows matched the shared columns of the archived food-metabolism
400-both run. The ecology tests verify equal decomposition over 30 ticks
with intervals 5, 10 and 30. Transport and stochastic growth can still
vary with step size. No balance settings have been selected.
