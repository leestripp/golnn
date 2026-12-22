# Single feeder, one stationary plant

## Protocol fixed before the pilot

Question: does repeated experience improve contact rates compared with the same untrained policy? Use eight independent small-brain initializations (42–49) for each distance, 3 and 10 units. Each world contains one feeder at the origin facing +Z and one beneficial plant straight ahead. Begin at energy 100. No teachers, neighbours, reproduction, spoilage or regrowth. Default energy costs, angular physics, sampled state policy and movement noise apply. No distance rewards. Contact means distance below one unit. Stop at consumption or 300 ticks, allowing refusals.

Train for 40 attempts with a fresh world and exploration stream per attempt. Preserve both neural policies and taste weights. Reset memory, pose, energy, age, reward baseline and pending credit. Credit the last action before the reset, including a final bite, using the ordinary next-tick energy calculation. Apply outstanding gradients using the actual partial batch size.

Primary comparison: before and after training freeze learning and replay the same 16 held-out exploration streams per seed and distance. Compare contact counts within each seed. Report consumption, closest approach and first contact time separately. Evaluation disables learning updates and retains stochastic action sampling. Trials within a seed are repeated measures. The fixed bearing tests this one task only.

## Results

| Start | Phase | Reached | Ate | Mean closest distance | Median first contact tick among hits |
|---|---|---:|---:|---:|---:|
| 3 | Before | 11/128 | 11 | 2.13 | 159 |
| 3 | Training | 16/320 | 15 | 2.32 | 107 |
| 3 | After | 0/128 | 0 | 2.51 | — |
| 10 | Before | 0/128 | 0 | 8.67 | — |
| 10 | Training | 0/320 | 0 | 8.81 | — |
| 10 | After | 0/128 | 0 | 8.71 | — |

At three units, six seeds lost contacts and two stayed at zero. No seed improved. The mean of per-attempt path lengths divided by duration increased from 0.160 to 0.200 units/tick, driven mostly by seeds 42 and 49. This measures movement, not progress towards food. At ten units no training attempt produced a bite. This pilot provides no evidence of learned approach. Both state and movement policies changed during training, so it cannot isolate which one caused the decline.

The [trial log](trials.csv) uses zero for first_contact when no contact occurred. Energy is measured before the terminal update. A second run reproduced the CSV byte for byte. To repeat from the repository root:

```sh
cmake --build build --target golnn_single_feeder
./build/golnn_single_feeder > build/single-feeder.csv
cmp build/single-feeder.csv experiments/single-feeder/trials.csv
```

The [self-supervised follow-up](self-supervision.md) improved displacement prediction but produced no increase in plant contacts.
