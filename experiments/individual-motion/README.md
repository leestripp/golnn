# Individual opponent response pilot

Protocol frozen before runs on the voxel working tree based on v0.11.0.
Five fresh paired seeds 501–505, 1800 ticks including warmup, one worker
each, 100 mixed agents, 150 spread plants, width 100, 20 cells per axis,
8000 dissolved units, default 30 tick interval. Teachers off, plant motion
learning on. Compare opponent learn versus explore for BOTH species.
Hypothesis: learning increases predator travel toward visible prey per
sighting over the full run. Require positive paired differences in at least
four seeds for directional support. Report every pair and range, no
significance claims. Secondary diagnostics: time to first hit, within-life
weight changes, inheritance, founders, population and attacks. Neither
first contact nor a positive inherited weight demonstrates learning.
No rule changes or population targets. Reject missing ticks, unmatched
starts, broken hit counts or inconsistent parentage.

## Results at tick 1,800

[All paired endpoints](summary.csv). Run `python3 experiments/individual-motion/run.py NEW_DIRECTORY`
then `python3 experiments/individual-motion/analyze.py NEW_DIRECTORY` from the repository root.
Use a new directory each time. The ten histories passed the checks above.

| Five-world mean | Learn | Explore |
|---|---:|---:|
| Predator travel along prey bearing per visible tick | 0.13874 | 0.00681 |
| Feeders | 379.2 | 773.2 |
| Predators | 609.6 | 171.8 |
| Hits on feeders | 7180.2 | 1925.0 |

All five differences in directed travel were positive, from 0.10719 to
0.14810 world units per visible tick. Both species changed modes together.
Both arms retained other learning and the same exploration mechanism.

In learn worlds, 34 of 50 predator founders ended with a positive opponent
weight. 37 of 50 founders hit prey versus 45 of 50 in explore. Of 2,998
predator births, 2,888 started with positive weight. Of 2,248 distinct
predators landing at least one hit, 1,464 first hit before the earliest
possible personal update to this weight (first sight plus 60 ticks, or
no sighting yet). Explore had 198 of 540 first hits in that time window.
Pooled counts weight populous families more heavily. Newborn proximity,
contact mechanics, inherited neural policies and opponent response all
remain possible contributors. No evidence here establishes direct teaching
between predators. Next isolate inheritance with matched sampling, then
toggle learning separately by species.
