# 15,000-tick baseline/combined analysis

> **Historical study.** This report describes an earlier simulation. Its settings, schema and results belong to the [predator archive](README.md). For the current model and run commands, see the [experiment guide](../README.md). Keep these results separate from the v5 stock run.

Each cell is mean ± sample standard deviation over 20 matched seeds. Predation events
are contact/update counts, not unique hunts. Combined includes energy learning and
thermoregulation, so this is not an isolated energy-learning comparison.

## Small brain

| variant | final agents | final predators | predation events | meat eaten | births | vegetation eaten |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.00 ± 0.00 | 0.00 ± 0.00 | 1134.05 ± 600.54 | 2.50 ± 2.48 | 131.10 ± 39.92 | 204.80 ± 69.92 |
| combined | 0.00 ± 0.00 | 0.00 ± 0.00 | 1201.20 ± 521.33 | 3.25 ± 3.16 | 102.10 ± 37.35 | 149.85 ± 62.87 |

Paired combined-minus-baseline 95% confidence intervals (exploratory):

| metric | mean paired delta | 95% CI |
|---|---:|---:|
| predation_events | +67.15 | [-155.24, +289.54] |
| meat_eaten | +0.75 | [-1.01, +2.51] |
| births | -29.00 | [-58.68, +0.68] |
| vegetation_eaten | -54.95 | [-104.76, -5.14] |

All 40 runs in this tier ended with zero total agents and zero predators.

## Medium brain

| variant | final agents | final predators | predation events | meat eaten | births | vegetation eaten |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.00 ± 0.00 | 0.00 ± 0.00 | 1698.35 ± 1417.83 | 4.65 ± 7.51 | 132.95 ± 41.01 | 198.10 ± 72.38 |
| combined | 0.00 ± 0.00 | 0.00 ± 0.00 | 1220.55 ± 551.93 | 3.25 ± 3.84 | 117.75 ± 35.26 | 166.90 ± 65.31 |

Paired combined-minus-baseline 95% confidence intervals (exploratory):

| metric | mean paired delta | 95% CI |
|---|---:|---:|
| predation_events | -477.80 | [-1168.10, +212.50] |
| meat_eaten | -1.40 | [-5.44, +2.64] |
| births | -15.20 | [-37.36, +6.96] |
| vegetation_eaten | -31.20 | [-71.36, +8.96] |

All 40 runs in this tier ended with zero total agents and zero predators.

## Large brain

| variant | final agents | final predators | predation events | meat eaten | births | vegetation eaten |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.00 ± 0.00 | 0.00 ± 0.00 | 1181.40 ± 363.90 | 2.75 ± 2.92 | 122.35 ± 38.42 | 177.40 ± 69.82 |
| combined | 0.00 ± 0.00 | 0.00 ± 0.00 | 1731.25 ± 2385.49 | 4.75 ± 9.83 | 108.80 ± 24.32 | 151.90 ± 39.49 |

Paired combined-minus-baseline 95% confidence intervals (exploratory):

| metric | mean paired delta | 95% CI |
|---|---:|---:|
| predation_events | +549.85 | [-476.93, +1576.63] |
| meat_eaten | +2.00 | [-1.88, +5.88] |
| births | -13.55 | [-34.95, +7.85] |
| vegetation_eaten | -25.50 | [-63.28, +12.28] |

All 40 runs in this tier ended with zero total agents and zero predators.

