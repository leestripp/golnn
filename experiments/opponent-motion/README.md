# Opponent steering pilot

## Protocol fixed before running

Test whether learning the sign of a local visual response makes feeders move away from predators and predators move toward feeders. The base neural networks, plant steering, physics, sensors, damage and energy rewards remain active and unchanged. No behaviour labels or teacher targets. Compare off, persistent exploration with no opponent updates, and learned opponent weights. All use teachers off, visual motion learn, 100 mixed agents, 150 spread plants, 100-unit world and seeds 400–403. One worker, 1,200 ticks including warm-up. Live seed 4101106989 is separate.

Primary measure per species is mean signed displacement per visible-opponent tick projected on the initial line of sight. Positive is toward the other species. Include zero movement. Evaluate learning minus exploration within each seed, report the range and signs. Require the expected change in all four seeds and the expected absolute sign in all learned runs for a consistent early response. Report no sightings as missing. Report attacks on feeders separately from cannibalism, plus final weights, populations and feeding. Correlated encounters, changing population composition and simultaneous learning prevent causal claims about individual intent or long-term persistence.

## Results at tick 1,200

Means across the four worlds. Signed travel is in units per visible-opponent tick. Positive means movement toward the nearest visible opponent.

| Mode | Feeder travel | Predator travel | Feeders | Predators | Hits on feeders | Cannibal hits | Beneficial meals | Toxic meals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 0.00032 | 0.00005 | 554.00 | 20.75 | 17.50 | 352.50 | 925.75 | 283.75 |
| explore | 0.00206 | 0.00692 | 407.75 | 142.50 | 1361.00 | 1855.00 | 805.25 | 212.25 |
| learn | -0.03360 | 0.14800 | 133.25 | 408.25 | 3989.00 | 20078.75 | 589.50 | 155.25 |

Paired change in feeder_toward ranged from -0.04858 to -0.02941.

Paired change in predator_toward ranged from +0.12812 to +0.16297.

Both species met the prespecified directional criterion. Every learning run had negative mean feeder weights and positive mean predator weights. There were fewer feeders and more predators in all four learning worlds than with exploration alone. Most attacks were between predators. Repeated hits count separately. The response is consistent with avoidance and pursuit, but improved escape success and stable coexistence remain unproven.

[Per-seed results](summary.csv). Run `python3 experiments/opponent-motion/run.py` from the repository root after building. The seed 400 learning run matched checksums with one and four workers at tick 200.
