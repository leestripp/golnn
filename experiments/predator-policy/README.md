# Predator energy-policy experiments

> **Core experiment:** Determine whether agents can learn behavior from sensors and energy preservation—not by programmatically forcing the behavior we want to observe. Hunger and satiation are valid shared sensory/energy features for both predators and prey. Teacher rules are supervision/baselines, never evidence of autonomous learning. Freeze hypotheses and settings before full experiments, and report negative results; never tune rules after seeing outcomes merely to obtain survival, pursuit, feeding, flocking, or another preferred behavior.


These results belong to the **continuous predator energy-policy** mechanics. Do not mix
them with earlier runs in which a supervised teacher pointed predators at prey or meat.

## Protocol

- 15,000 ticks; 300 initial agents; 200 initial food; world size 100.
- Small, medium, and large standardized brain tiers.
- Matched seeds 42–61, 20 seeds per variant, 12 workers.
- `baseline`: energy policy gradients disabled and thermoregulation disabled.
- `combined`: energy policy gradients enabled and thermoregulation enabled.
- Both variants use the same stochastic predator exploration and have no pursuit teacher.
- Food lifetime is 1,800 ticks for vegetation, toxic vegetation, and meat.
- Each CSV row is flushed immediately. Rerunning the same command resumes saved pairs.

This baseline/combined comparison includes both energy learning and thermoregulation, so
it estimates their combined effect, not an isolated predator-learning effect. The runner
also supports `learning_only` and `thermoregulation_only` for a factorial follow-up.

## Reproduce

```bash
for tier in small medium large; do
  python3 tools/ab_experiment.py \
    --ticks 15000 --seeds 20 --workers 12 --brain-tier "$tier" \
    --variants baseline,combined \
    --output "experiments/predator-policy/${tier}-baseline-combined-15000.csv"
done
```

## Results

Full means, standard deviations, and paired exploratory confidence intervals are in
[`analysis-15000.md`](analysis-15000.md).

| tier | status | baseline | combined |
|---|---|---|---|
| small | complete | 0 agents; 0 predators at 15k | 0 agents; 0 predators at 15k |
| medium | complete | 0 agents; 0 predators at 15k | 0 agents; 0 predators at 15k |
| large | complete | 0 agents; 0 predators at 15k | 0 agents; 0 predators at 15k |

Interpret predation events, meat consumption, surviving predators, population, and energy
together. More predation contacts are not by themselves evidence of learned pursuit, and
zero surviving predators can truncate later learning even in a 15,000-tick run.

## Small-tier outcome and telemetry

All 40 small-tier runs ended with zero agents. Baseline averaged 1,134.0 predation events
and 2.5 meat items eaten; combined averaged 1,201.2 and 3.25 respectively. These totals
include early activity and must not be read as sustained survival.

Seed-42 telemetry is in `telemetry/small-seed42-{baseline,combined}.csv`:

| variant | predator population | whole population | useful interpretation |
|---|---|---|---|
| baseline | 2 at tick 3,000; 0 at 3,800 | 262 feeders at 5,000; 0 at 9,100 | early contacts, no predator persistence |
| combined | 2 at 3,000; 1 at 5,000; 0 at 5,100 | 265 feeders at 5,000; 0 at 9,000 | more early food activity, no sustained hunting |

Combined seed 42 ate six meat items by tick 4,000 versus zero in baseline, but this did
not prevent collapse. Feeders subsequently starved while vegetation remained present, so
final-tick comparisons are mostly extinction measurements. The later 6,000–10,000 ticks
provide little or no predator-learning signal.

Exploratory paired 95% confidence intervals for combined minus baseline (20 seeds) include
zero for predation events (+67.2, CI -155.2 to +289.5) and meat eaten (+0.75 items,
CI -1.01 to +2.51). Combined had fewer total births (-29.0, CI -58.7 to +0.7). These are
not positive learning results. Combined also changed feeder food consumption, which is a
reminder that the variant includes thermoregulation and nonlinear ecosystem effects.

## Medium-tier outcome

All 40 medium-tier runs also ended extinct. Baseline averaged 1,698.3 predation events and
4.65 meat items; combined averaged 1,220.5 and 3.20. Increasing brain size did not produce
survival under this reward/exploration setup. End-of-run predator and population effects
are exactly zero because both variants have no survivors in every seed.

## Reward-path verification

Before resuming the matrix, an integration test placed a deterministic predator and feeder
together and produced an actual +5 predation transfer. On the next tick the measured energy
outcome was +4.95 after metabolism, giving the expected +0.099 normalized reward. The test
verified a non-zero gradient for the previously sampled predator movement action. The
matched no-learning control left the movement brain checksum exactly unchanged. Together
with the standalone positive/negative gradient-sign test, this rules out a disconnected or
sign-reversed reward path as the explanation for the population results.

## Rotation and propulsion follow-up

The 20,000-sample quaternion check exposed the zero-centered normalization problem. Identity-anchored residuals with translation stddev 0.1 and rotation stddev 0.02 reduced measured turning, and translation magnitude became throttle with a 0.10/unit cost. The full 20-seed, 15,000-tick output is `small-baseline-learning-propulsion-15000.csv`; **all 40 runs ended extinct**. Mean turning was 5.07 degrees/tick baseline and 7.43 learning-only. See `analysis-propulsion-15000.md` for paired intervals and seed-42 telemetry. Do not mix this schema with earlier matrices.

## Frozen shared-hunger follow-up

Post-hoc food-value, food-floor, flee-radius, reproduction, and attack-cooldown pilots are not valid evidence and were removed. The next independent experiment restores original 5-for-5 predation, 50-energy meat/vegetation, original regrowth/flee/reproduction rules, and shared 0.02 basal plus 0.02/unit propulsion. Both feeders and predators receive normalized hunger in movement and state inputs. Healthy reserve is 1.5 times reproduction energy; surplus is wasted and costs 25% of the excess. There is no hard eating gate or timer. Output: `small-hunger-15000.csv`. The full matrix completed 40 runs; all ended extinct and food-outcome paired intervals included zero. See `analysis-hunger-15000.md`. The negative result is retained without model changes.

## Large-tier outcome and overall conclusion

All 40 large-tier runs ended extinct. Baseline averaged 1,181.4 predation events and 2.75
meat items; combined averaged 1,731.2 and 4.75, with large variance and paired intervals
that include zero. No tier produced a surviving population in any seed.

Across all 120 runs, the requested mechanism change is implemented and the integrated
reward path is verified, but there is **no evidence of sustained learned hunting**. The
exploration/ecology setup did not support it. The identity-anchored rotation and
propulsion-cost follow-up is documented separately above and must be judged on its own
survival, turn-rate, and food-outcome measurements.
