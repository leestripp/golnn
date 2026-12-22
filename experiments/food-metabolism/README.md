# Nutrition and metabolism pilot

Frozen before running. Compare the archived no-cannibalism learn endpoints
with (1) a target of one beneficial plant per feeder, then (2) the same food
settings with predator basal cost raised from 0.02 to 0.03. Expect more
beneficial plants and feeders in step one, fewer predators in step two.
Compare paired counts at tick 1200, seeds 400–403, 100 mixed agents, 150 spread
plants, world 100, one worker, teachers off, both motion modes learn.
These short runs cannot demonstrate long-term stability.

Run `python3 experiments/food-metabolism/run.py` from the repository root.
The food arm uses `--equal-basal-cost`. Initial shared history fields matched.
All arms exclude cannibalism. Starting reserves and learning were unchanged.

| Four-seed mean at tick 1200 | Beneficial plants left | Beneficial meals to date | Feeders | Predators | Hits on feeders |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 86.75 | 694.5 | 218.75 | 354 | 3554 |
| Food only | 69.5 | 1183.25 | 305.5 | 502.5 | 5299.5 |
| Food and metabolism | 90.5 | 1126.75 | 236.75 | 549.5 | 5776.5 |

Beneficial meals are total vegetation eaten minus toxic meals. The food change
increased average intake but left fewer beneficial plants than expected at the
endpoint. Feeder counts rose in three pairs and predator counts in all four.
With the additional metabolism change, feeders fell in all four pairs and
predators rose in three compared with food alone. The predicted predator
reduction was absent. Hits are repeated contacts and do not count kills.
