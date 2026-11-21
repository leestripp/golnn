# Identity-anchored predator rotation and propulsion: 15,000-tick results

> **Core experiment:** Determine whether agents can learn behavior from sensors and energy preservation—not by programmatically forcing the behavior we want to observe. Hunger and satiation are valid shared sensory/energy features for both predators and prey. Teacher rules are supervision/baselines, never evidence of autonomous learning. Freeze hypotheses and settings before full experiments, and report negative results; never tune rules after seeing outcomes merely to obtain survival, pursuit, feeding, flocking, or another preferred behavior.


## Protocol and mechanical changes

Small tier, 300 initial agents, 200 initial food, world 100, 12 workers, matched seeds
42–61. Both variants disable thermoregulation; `baseline` also disables energy policy
gradients. Predator quaternions are identity-anchored residuals with translation/rotation
exploration stddev 0.1/0.02. Translation magnitude is the throttle and costs 0.1 energy
per accepted world unit after boundary clamping. Feeders are unchanged.

Raw output: `small-baseline-learning-propulsion-15000.csv`.

## Flat 0.10 propulsion-cost result

| variant | final agents | final predators | predation events | meat eaten | lifetime turn deg/tick |
|---|---:|---:|---:|---:|---:|
| baseline | 0.00 ± 0.00 | 0.00 ± 0.00 | 2062.75 ± 2003.54 | 9.60 ± 10.07 | 5.07 ± 0.54 |
| learning_only | 0.00 ± 0.00 | 0.00 ± 0.00 | 1687.45 ± 2167.33 | 8.75 ± 11.22 | 7.43 ± 2.17 |

**All 40 runs ended extinct.** Identity anchoring fixes the arbitrary-heading mechanism,
but neither variant sustains the ecosystem at this horizon. More predation contacts in
baseline are not evidence of learned hunting.

Exploratory paired learning-minus-baseline 95% confidence intervals (normal approximation):

| metric | mean paired delta | 95% CI |
|---|---:|---:|
| predation_events | -375.30 | [-1599.98, +849.38] |
| meat_eaten | -0.85 | [-7.19, +5.49] |
| predator_turn_deg | +2.37 | [+1.51, +3.23] |
| births | +9.10 | [-9.98, +28.18] |
| vegetation_eaten | +10.90 | [-20.69, +42.49] |
| food_decayed | +17.30 | [-8.38, +42.98] |

Learning-only turning was higher in this sample. That is compatible with a policy changing
its movement, but not evidence that it learned a useful direction. Survival and food
outcomes do not support a success claim.

## Seed-42 telemetry

Files: `telemetry/small-seed42-{baseline,learning}-propulsion.csv`.

| tick | baseline agents / predators | learning agents / predators | baseline meat | learning meat |
|---:|---:|---:|---:|---:|
| 100 | 329 / 58 | 329 / 58 | 0 | 0 |
| 1,000 | 385 / 61 | 395 / 61 | 3 | 2 |
| 2,000 | 355 / 11 | 364 / 7 | 8 | 3 |
| 3,000 | 350 / 11 | 379 / 2 | 14 | 4 |
| 4,000 | 295 / 6 | 337 / 2 | 18 | 5 |
| 5,000 | 250 / 5 | 270 / 0 | 23 | 5 |
| 6,000 | 15 / 2 | 31 / 0 | 23 | 5 |
| 8,000 | 1 / 0 | 0 / 0 | 23 | 5 |
| 10,000 | 0 / 0 | 0 / 0 | 23 | 5 |

Learning-only predators disappear before the full autonomy ramp has much useful time to
operate. Baseline seed 42 is an unusually high-predation outlier (8,938 contacts and 23
meat), yet still collapses. Early energy pressure is therefore a plausible reason learning
cannot acquire enough food-outcome experience, not a proven sole cause.

## Subsequent post-hoc pilots rejected

Food-value, food-floor, flee-radius, reproduction, and attack-cooldown changes made after seeing these outcomes were post-hoc tuning, not controlled evidence. Their outputs were removed. The independent `small-hunger-15000.csv` matrix used a frozen shared hunger/satiation model for both agent types. All 40 runs ended extinct and food-outcome paired intervals included zero; see `analysis-hunger-15000.md`.
