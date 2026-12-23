# Feeder reproduction pilot

Frozen before testing on the local voxel and predator-surplus working tree
based on v0.11.0. Compare feeder equal split at 110 with 165 adult plus
55 offspring surplus. Seeds 801–803, 1,200 ticks including warmup, one
worker, 100 mixed agents, 150 spread plants, cube width 100, 20 cells per
axis, default climate and nutrients, teachers off, both motion modes learn,
baseline response mutation, predator surplus and hit gain 5.

Expect fewer feeder births with surplus in at least two pairs. Report paired
differences and range, first birth, both populations, and per-birth parent
and child deaths within 100 ticks, excluding births after tick 1100.
Repeated parents and different birth times limit interpretation. No claim of
long-term balance or causal survival benefit. Reject missing samples, differing
founders, inconsistent birth counts or wrong newborn energy. No post-hoc tuning.

## Results at tick 1,200

[Per-seed results](summary.csv). Feeder births fell by 89, 173 and 147
(range 89–173). Mean births fell from 181 to 44.7. First births shifted
from ticks 34–40 to 166–335. Mean living feeders fell from 224.3 to
109.7 and mean predators from 41.3 to 31. All three pairs met the
predefined directional criterion.

Among births with complete follow-up, the legacy group recorded 8 parent
and 7 child deaths within 100 ticks across 388 births. Surplus recorded
1 parent and 2 child deaths across 97 births. These sparse events do not
demonstrate improved survival. Fewer births could hinder recovery.

Run `python3 experiments/feeder-birth/run.py NEW_DIRECTORY` from the repository
root, then `python3 experiments/feeder-birth/analyze.py NEW_DIRECTORY`.
