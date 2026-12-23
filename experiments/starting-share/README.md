# Starting predator share

Before running, predict that 5 or 2 predators per 100 founders will reduce
attacks per feeder tick and raise beneficial bites per feeder tick through
tick 1500 compared with 10. Check feeder count at 2500 for persistence.
Use the watched seed 3292227156 and seeds 1101 and 1102. Changing the mix
can change founder positions, tier composition and RNG draws. Compare
worlds, not individual trajectories. Keep food, brains and costs fixed.

Run `bash experiments/starting-share/run.sh NEW_DIRECTORY` then
`python3 experiments/starting-share/analyze.py NEW_DIRECTORY` from the repo
root. Rates are cumulative per 1,000 feeder ticks from each feeder's last
recorded age through the cutoff. Hits include nonfatal attacks. Beneficial
bites exclude toxic meals.

The watched GUI history ended at tick 7450 with 12 predators. The last
feeder died at tick 5125. Of 905 feeder lives, 846 ended by attack, 33
by plant and 26 by energy depletion. At tick 1500 two starting predators
reduced attack rates across all seeds. Beneficial feeding rates also
fell in all three, contrary to the prediction. Five predators gave mixed
results, including an increased hit rate on seed 1101.

At tick 2500 two founders left 226, 76 and 177 feeders versus 30, 24
and 27 with ten. Predators still outnumbered feeders in every world.
See [all counts and rates](results.csv). We kept the 10% default.

In the watched world, ticks 1001–1500 yielded 4021 hits and 145 meat
meals over 49,604 predator ticks versus 1153 good bites and 491 toxic
bites over 241,185 feeder ticks. Between ticks 1501 and 2000 the 9322
hits dealt 46,610 damage versus 30,650 potential energy from 613 good
plants. These are event totals before storage, costs and reward clipping.
