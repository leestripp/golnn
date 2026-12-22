# Predator diet pilot

Hypothesis fixed before running. Eliminating attacks on predators and treating
conspecifics as neighbours may reduce predator losses and increase feeder hits.
Compare cumulative feeder hits and both population counts at tick 1200 against
the archived opponent-motion learn runs, seeds 400–403. Same 100 mixed agents,
150 spread food, world 100, one worker, teachers off, both motion modes learn.
Check identical initial histories and zero cannibal hits. This short paired
comparison cannot establish coexistence or isolate sensory and diet effects.

Run `python3 experiments/no-cannibalism/run.py` from the repository root.
The comparison uses [historical runs](../opponent-motion/summary.csv) and the
[new endpoints](summary.csv). Tick-zero rows matched for every pair.

| Mean at tick 1200 | Historical | Feeder and meat diet |
| --- | ---: | ---: |
| Feeders | 133.25 | 218.75 |
| Predators | 408.25 | 354 |
| Hits on feeders | 3989 | 3554 |
| Hits on predators | 20078.75 | 0 |

Feeder counts increased in all four pairs, while predators still outnumbered
feeders in every run. Seed 403 had more predators and more feeder hits.
The predicted increase in average feeder hits did not occur. Metabolism,
startup reserves, movement constraints and learning settings were unchanged.
