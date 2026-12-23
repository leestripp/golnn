**Archived and rejected.** The delay imposed behavior. Its implementation
and command-line option were removed. The commands below describe the
historical pilot only.

# Attack recovery pilot

Frozen before running. Compare zero vs five blocked attack ticks after
a hit (at most one hit per six ticks, about 0.2 s). Use the 10-predator
controls from starting-share, seeds 3292227156, 1101 and 1102, through
tick 1500. Predict fewer hits per 1000 predator ticks and fewer predator
births. Check feeder count and good bites per 1000 feeder ticks for
compensating crowding. Keep scavenging, damage and learning unchanged.
This is an early pressure test, not an extinction endpoint.

Run `bash experiments/attack-recovery/run.sh NEW_DIRECTORY`, then
`python3 experiments/attack-recovery/analyze.py STARTING_SHARE_DIRECTORY NEW_DIRECTORY`.
Controls used one worker and recovery used three. Founder records matched.
[Results](results.csv) use cumulative ages per species. In all three pairs
hit rates and predator births fell, feeder populations rose and beneficial
bites per feeder tick fell. The mean of per-world hits per 1,000 predator
ticks fell from 73.35 to 22.82. This measures opportunities for reward,
not the net gradient. Long-term coexistence remains untested.
