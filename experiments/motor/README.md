# Feeder steering diagnostic

[Experiment guide](../README.md) · [Model reference](../../docs/model.md) · [Stock population study](../food-learning/stock-1073256351.md)

The question was whether the movement controller could execute a visible goal across new poses. The comparison used the same test harness, seed range and scenarios for three successive builds. The controller changes were applied together in the final build. This does not isolate their independent effects.

The three initial builds used perception v4. The [v0.10.1 rerun](v5.csv) with the expanded v5 inputs also reached 256/256 targets, with mean first-step progress 0.920 and mean final distance 0.423. Two consecutive v5 runs produced identical CSVs.

The current executable reproduces the v5 row. The other three rows record historical builds. Run from the repository root.

```sh
./build/golnn_motor > build/motor-check.csv
cmp build/motor-check.csv experiments/motor/v5.csv
```

## Protocol

Each of 16 small brains (seeds 42–57) trained for 60 episodes of 30 steps at learning rate 0.05. Each episode reset the pose and observations while carrying forward movement weights. The existing feeder teacher selected states and supplied movement goals. Training used a single stationary plant ten units away with random horizontal and vertical bearings. Evaluation used 16 fresh scenarios per brain, no motor updates and a 120-step limit. A hit required distance below one unit. The test bypasses consumption and reproduction. Trials sharing a brain are correlated.

| Controller | Hits / 256 | Mean first-step progress | Mean final distance |
|---|---:|---:|---:|
| [Previous reduced-range build](old.csv) | 2 | 0.059 | 15.68 |
| [Body-relative inputs and scaling](body.csv) | 3 | 0.084 | 19.47 |
| [Same inputs plus learned linear connections](direct.csv) | 256 | 0.917 | 0.43 |
| [v0.10.1 with v5 plant sensors](v5.csv) | 256 | 0.920 | 0.42 |

The intermediate build finished farther away on average. The final build improved supervised steering. This test does not demonstrate autonomous pursuit, predator learning or stable survival.

## Historical world check before plant recognition

Seed 42, 100 agents, 50 food, world width 100, one worker, 4,500 ticks, small brains, learning and group savings enabled. The reduced-range build ended with 18 feeders, zero predators and 33 plants eaten. The final build ended with 724 feeders, one predator and 5,230 plants eaten including 1,285 toxic plants. In ticks 2,301–4,500, surviving feeders in HUNT with a visible plant moved closer to its start-of-step position on 144,842 of 144,855 observed steps, compared with 29,172 of 53,160 previously. This excludes newborns and steps ending in death. The populations, food regrowth and interactions diverged. One seed cannot establish general survival or explain the predator decline.
