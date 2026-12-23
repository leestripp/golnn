# Predator intake and reproduction pilot

Frozen before testing, based on v0.11.0 plus the local voxel, tracking and
mutation changes. Seeds 701–703, 1200 ticks including warmup, one worker,
100 mixed agents, 150 spread plants, width 100, 20 cells per axis, 8000
dissolved nutrients, 30-tick interval, teachers off, both motion modes
learning, baseline response mutation. Plant gain 50, toxic penalty 25,
meat gain 50. Each hit debits 5 even on a nearly depleted feeder.

Compare legacy splitting at 5 intake with surplus funding at 5. Then compare
5, 2.5, 1 and 0 gross intake per hit under surplus funding. Zero keeps
automatic attacks and meat feeding. It does not implement active carcass
selection. No change to energy cost, contact mechanics or sensors.

Primary endpoint is cumulative predator births. Expect fewer births in
surplus vs legacy and zero vs 5 in at least two of three paired seeds for
each comparison. Report each pair, mean and range, no significance or
coexistence claim. Secondary endpoints are first predator birth, both
populations, attacks, meat and reserve use. Reject missing samples, unmatched
founders, inconsistent birth counts or failed accounting. Preserve null
and contrary outcomes. No tuning after results.

## Observations

[All 15 endpoints](summary.csv). Means at tick 1,200 across three worlds.
Hits include repeated contact. Meat counts consumed carcasses.

| Birth rule | Hit gain | Predator births | Feeders | Predators | Hits | Meat | Mean committed reserve across world |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy | 5 | 68.7 | 239.0 | 78.7 | 737.3 | 45.0 | 0 |
| Surplus | 5 | 13.3 | 288.7 | 23.3 | 308.0 | 17.3 | 184.7 |
| Surplus | 2.5 | 6.7 | 292.0 | 16.7 | 289.0 | 17.3 | 179.4 |
| Surplus | 1 | 2.0 | 297.7 | 12.0 | 213.0 | 11.0 | 156.2 |
| Surplus | 0 | 2.0 | 288.3 | 12.0 | 236.3 | 11.7 | 36.9 |

Both primary contrasts met the stated criterion in all three pairs.
At gain 5 the new birth rule reduced births by 49, 43 and 74 (range
43–74), moving first birth from tick 1 to ticks 494, 380 and 544.
Within the new model, zero vs 5 reduced births by 12, 16 and 6
(range 6–16). Zero still produced attacks and two predator births in
each world through meat consumption. Lower gain did not reliably increase
feeder counts. These are early measurements. The new rule changes both
the timing of births and how excess intake is stored. The study cannot
separate those mechanisms or establish long-term stability.

From the repository root run `python3 experiments/predator-intake/run.py NEW_DIRECTORY`
and `python3 experiments/predator-intake/analyze.py NEW_DIRECTORY` to print the summary.
The first command requires a fresh directory.
