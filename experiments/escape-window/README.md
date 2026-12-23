# Opponent learning windows

Pre-run protocol. Seeds 3123418581, 1101, 1102. Test shared 60 (control),
30 and 15 tick opponent windows plus a feeder-only 15 tick diagnostic
(predators remain at 60). Keep plant learning at 60. No teachers, 90/10
mixed founders, current voxel GUI settings. One worker per world.
Hypothesis: shorter windows make feeder movement more outward by tick 1500
and reduce cumulative hits per 1000 feeder ticks. Require consistent
improvement across seeds on both to recommend changing defaults.
Record signed projected displacement per sighting for each species,
attack deaths, both counts and hits. Report negative findings.
A shorter window also resamples exploration sooner and sums fewer rewards.
No inference of long-run coexistence.

## Results

Use `bash experiments/escape-window/run.sh NEW_DIRECTORY` followed by
`python3 experiments/escape-window/analyze.py NEW_DIRECTORY` from the root.
[Results](results.csv) use each life's latest age for exposure. Negative
projection is movement away from the nearest visible opponent. This
includes contact corrections and does not measure pairwise separation.

Both shared shorter windows reduced hits on every seed. Neither consistently
increased outward feeder movement. Feeder-only shortening increased outward
movement on every seed but increased hits on two. Retain 60 by default.
The watched seed's baseline matched all common GUI fields through tick 1500.

Run `python3 experiments/escape-window/timing.py HISTORY.agents.csv` for
first events. In the full GUI run on seed 3123418581, among lives recording
both events the median first sight to first hit gap was 263 ticks for 857
feeders and 39 for 477 predators. These may be distinct encounters. Of 823
attack deaths, 533 occurred within 60 ticks of first hit and only 52 within
60 ticks of first sight. At tick 1500, 29 of 490 living feeders had opponent
weights at or below −0.2 and 89 of 101 predators at or above +0.2. These
thresholds describe one exploration standard deviation, not a skill test.
