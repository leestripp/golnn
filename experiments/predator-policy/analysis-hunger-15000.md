# Shared hunger and overeating: 15,000-tick results

> **Core experiment:** Determine whether agents can learn behavior from sensors and energy preservation—not by programmatically forcing the behavior we want to observe. Hunger and satiation are valid shared sensory/energy features for both predators and prey. Teacher rules are supervision/baselines, never evidence of autonomous learning. Freeze hypotheses and settings before full experiments, and report negative results; never tune rules after seeing outcomes merely to obtain survival, pursuit, feeding, flocking, or another preferred behavior.

## Frozen model

Both feeders and predators receive `hunger = clamp(1 - energy / healthy_reserve, 0, 1)` in movement and state inputs. Healthy reserve is 1.5 times reproduction energy. Positive food energy above that reserve is discarded and costs 25% of the excess; ordinary energy-delta learning can therefore discourage overeating without a food-specific reward. There is no hunger-driven action override, hard eating gate, attack cooldown, food floor, altered flee radius, or reproduction bonus.

Both types use identity-anchored rotations, 0.02/tick basal metabolism, and 0.02 energy per accepted world unit. Predation is the original conserved 5-for-5 transfer; meat and vegetation provide 50. Original adaptive regrowth, fleeing, and reproduction thresholds remain.

Command:

```sh
python3 tools/ab_experiment.py --ticks 15000 --seeds 20 --workers 12 \
  --brain-tier small --variants baseline,learning_only --propulsion-cost 0.02 \
  --output experiments/predator-policy/small-hunger-15000.csv
```

## Result: negative for survival and learned food outcomes

All **40/40 runs ended extinct** (20 baseline and 20 learning-only). The completed CSV has 40 data rows; no seed is omitted.

| Metric (end-of-run mean ± sample SD) | Baseline | Learning-only |
|---|---:|---:|
| Surviving agents | 0 | 0 |
| Surviving predators | 0 | 0 |
| Predation events | 6,047.3 ± 6,595.9 | 4,410.4 ± 2,598.8 |
| Meat eaten | 36.6 ± 17.1 | 38.5 ± 14.8 |
| Predator turning, degrees/tick | 5.03 ± 0.42 | 7.95 ± 1.02 |
| Spoiled food | 617.4 ± 37.6 | 629.6 ± 28.6 |

Paired learning-only minus baseline intervals use t(19) 95% confidence:

| Difference | Paired mean | 95% interval |
|---|---:|---:|
| Predation events | -1,636.9 | [-4,787.2, +1,513.4] |
| Meat eaten | +1.95 | [-7.95, +11.85] |
| Predator turning | +2.92 | [+2.44, +3.40] |

The food-outcome intervals include zero. Turning differs, but movement differences are not evidence of useful hunting or food learning. Hunger was available to both types and overeating affected generic energy, yet the ecosystem did not remain viable long enough to support a learned-survival claim.

**Conclusion:** this model does not demonstrate learned survival, hunting, feeding restraint, or flocking. It also does not prove that sensor-plus-energy learning is impossible. The negative result is retained without further outcome-driven tuning.
