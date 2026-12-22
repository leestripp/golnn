# Continuous single-feeder check

## Protocol fixed before running

Use 20 new seeds, 200–219. Start one small feeder at the origin in a 100-unit cube with 150 spread plants (default 25% toxicity). Run 2,400 ticks or until death with no resets, regrowth, spoilage or reproduction. Use the same frozen base networks and stochastic policies as the [mixed test](mixed.md). Compare frozen, trait exploration without updates, learned shared gain, and learned two-trait gain. Use the previous tick's visual traits (zero initially) to weight the current bearing. Keep perturbations fixed for 60 ticks. Update from the same centered energy return once per window. Use identical weight perturbations in both trait arms. The frozen arm has no perturbations.

Primary comparison: beneficial bites per run in the trained trait arm versus matched exploration alone. Report harmful bites, ticks survived and final energy too. Test retained learning every seed by removing perturbations after training, then using the mixed protocol's 16 held-out directions per plant type at 10 units on fresh copies. Count dead training runs in aggregate, evaluating their last completed policy. Evaluation does not update any weights. This is a single feeder in a finite field, not a population survival test.

## Results

| Controller | Reached 2,400 ticks | Mean beneficial bites | Mean harmful bites | Mean end energy | Beneficial probes / 320 | Harmful probes / 320 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 20/20 | 0.05 | 0.05 | 45.56 | 0 | 0 |
| Exploration alone | 18/20 | 3.95 | 1.85 | 108.43 | 0 | 0 |
| Shared gain | 19/20 | 16.55 | 6.90 | 130.44 | 272 | 272 |
| Trait weights | 20/20 | 12.15 | 2.60 | 138.69 | 300 | 128 |

Trait weights increased beneficial bites in 19 of 20 matched seeds, with one tie. Compared with exploration alone, harmful bites also rose, from 37 to 52 total. Their fraction of all bites fell from 31.9% to 17.6%. The shared controller consumed the most beneficial plants, but showed no discrimination in probes. End energy counts deaths as zero. Frozen agents could survive this short window on reserves.

Frozen probes disable weight perturbations and updates but retain ordinary per-tick movement noise. The trait policy reached beneficial plants more often in 13 seeds, equally often in six, and less often in one. The 320 probes per outcome represent repeated measurements of 20 policies. These results support partial transfer, with unreliable avoidance. No claims about population persistence or predator behaviour follow.

[Lifetime records](lifetime.csv) · [Frozen probes](probes.csv) · [Summary](lifetime-summary.csv) · [Reproduction](README.md#reproduction)
