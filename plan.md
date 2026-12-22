# GameOfLifeNN research plan

See the [v0.11.0 handoff](HANDOFF.md) for the latest observation and reproduction commands.

- [ ] Audit energy transfers, carcass energy and escape after contact. Test a finite prey budget, digestion and bite recovery independently.
- [x] Count beneficial plants for adaptive and emergency regrowth, then increase predator basal cost to 0.03. [Paired pilot](experiments/food-metabolism/README.md) showed higher intake but no average predator reduction at tick 1,200.
- [x] Remove predator cannibalism and fallback prey sensing. [Four matched seeds](experiments/no-cannibalism/README.md) had more feeders at tick 1,200. Long-term coexistence remains open.
- [ ] Proposed balance test. Compare the current predator starting reserve with a below-threshold start, holding metabolism and learning fixed. Record first births, hits per feeder and time to extinction. Freeze settings before running.

**Next question.** Can the feeder results be repeated across seeds, and which parts depend on supervision, personal experience, social learning or inheritance?

Keep the current [model](docs/model.md) as the reference. Use sensory information and energy outcomes throughout. Keep predator pursuit free of teacher steering, plant labels out of teacher decisions and grouping free of neighbour-following rewards.

## Learned directional responses

- [x] Phase 1. Give each species a signed, energy-trained response to the nearest visible member of the other species. Combine it with existing motor signals before physics. Compare actual movement against matched exploration and distinguish feeder attacks from cannibalism. The [four-seed pilot](experiments/opponent-motion/README.md) found opposite signed movement in all four worlds. Predator numbers rose sharply and cannibalism dominated hits.
- [ ] Measure escape after first contact and longer-term coexistence separately from movement direction.
- [ ] Phase 2. Test a separate response to visible meat in predators, with no pursuit target.
- [ ] Phase 3. Test neighbour and sound responses independently. Keep observations separate from rewards.
- [ ] Phase 4. Test learned modulation by hunger with no prescribed risk or feeding rules.

## Established baseline
- [x] Test [energy-trained directional weights](experiments/sensor-motion/README.md). In the continuous single-feeder check, 19 of 20 seeds gained beneficial bites over matched exploration. Harmful bites also increased.

- [x] Run the [single-feeder pilot](experiments/single-feeder/README.md). No learned approach at either distance. Separate state and motor updates in a follow-up.

- [x] Add decaying eligibility traces for autonomous state decisions and predator motor actions. Verify signed delayed updates. The [teaching comparison](experiments/teaching/README.md) stopped before completion. Behavioral effects remain unmeasured.

- [x] Charge both species for additional hidden neurons. Record the rate in history and preserve the flat-cost comparison.

- [x] Build deterministic seeded simulations, spatial grids, worker and scalar controls, mixed brain tiers, immutable snapshots and independent Vulkan and OpenGL rendering.
- [x] Carry recurrent memory between ticks, credit the sampled transition before optimizer updates and exclude energy transferred to offspring from parental loss. Reset newborn memory and pending updates.
- [x] Shorten sensing ranges, handle the origin and world bounds, and prevent actions following lethal interactions. Confirm one-step learning and scalar/batched equivalence in the test suites.
- [x] Express motor inputs and targets in the same body frame, scale large inputs and add a learned direct path. The [v5 steering diagnostic](experiments/motor/README.md) reached 256/256 targets with frozen weights and teacher-supplied goals.
- [x] Add distinguishable plant traits, taste-based acceptance, inherited food preferences and observed bite outcomes. Record refusals, observer–meal pairs, control settings and seed in GUI history.
- [x] Archive the [untouched stock run](experiments/food-learning/stock-1073256351.md). Feeders persisted beyond two maximum lifespans. Predators disappeared by tick 4,800. The stock run cannot establish learned flocking or a social advantage.
- [x] Record the [paired reversal pilot](experiments/food-learning/README.md). Both groups accepted most toxic contacts in the last window. Additional seeds and individual trajectories are needed.

## 1. Make the next comparisons interpretable

- [ ] Freeze each study’s hypothesis, revision, settings, seeds, horizon, primary metric, uncertainty method and failure criteria. Add run manifests and reject incompatible resumes. Keep all negative results. Never adjust rules after observing an outcome to obtain a preferred behaviour.
- [ ] Record first gains, time to extinction by species, survival by lineage, accepted travel and exposure to teacher goals. Audit terminal credit when an agent dies before the next update.
- [ ] Track offers, refusals, repeated contact, observed meals and predicted acceptance per individual. Account for inherited weights, plant availability and age when measuring changes in preference.
- [ ] Measure movement alignment and persistence alongside proximity. Compare with density-matched controls that account for food patches, nearby births and thermoregulation.

## 2. Test the milestone across seeds

- [x] Balance new mixed populations by species and tier. Report the six counts in the GUI, history and benchmark output. Preserve the single-tier benchmark for historical comparisons.
- [ ] Compare growth per founder within each species across multiple seeds. Track tier-specific reproduction and mortality before interpreting changes in population share.

- [ ] Repeat stock conditions on held-out seeds. Report survival by species, time series, births, energy, plant acceptance and uncertainty including extinct runs.
- [ ] Compare personal learning with and without observation under both stable and reversed profiles. Keep both plant varieties distinguishable. Analyse matched differences between seeds and within surviving individuals.
- [ ] Use the [sampled control](experiments/README.md#compare-policies) for energy learning. Evaluate frozen initial and trained policies on unseen worlds. Isolate the feeder teacher-goal channels and report supervision separately.
- [ ] Compare inheritance and mutation with within-lifetime updates. Add checkpoints for world state, RNGs, policy weights, hidden memory and pending credit.

## 3. Investigate predator learning and delayed consequences

- [ ] Measure sensing opportunities, pursuit progress, turning, activation saturation and gradient norms. Check numerical gradients before changing capacity.
- [ ] Compare one-transition training with short truncated backpropagation through time on tasks requiring memory. Separately test bounded discounted returns or eligibility traces, including delayed losses and terminal updates.
- [ ] Evaluate a small critic predicting future energy changes. Compare its held-out prediction error and policy outcomes with the existing running baseline.
- [ ] Test separate gain, loss, uncertainty and downside-risk predictions using equal-mean opportunities at different reserves. Let agents learn any risk preference.

## Deferred work

Test closing speed, relative motion, scent and sound changes, explicit presence inputs and previous commands one at a time. Consider [sensor attention](docs/sensors-as-attention.md), pooled experience, exploration schedules and evolvable learning settings in independent studies. Profile allocations, CPU throughput and renderer timing before considering GPU compute. Preserve a deterministic CPU reference and extend thread and grid stress coverage.

## Historical context

The [predator archive](experiments/predator-policy/README.md) includes 120 original runs, 40 propulsion runs and 40 hunger runs. Every population was extinct at the recorded endpoint under those earlier mechanics. The later sensor-range diagnostic on seed 42 increased plant consumption from 8 to 33 but ended at tick 4,500 with 18 feeders versus 24 and no predators in either run. The motor and plant-learning changes came afterwards. Keep these results separate. The earlier milestone plan is available with `git show 9cf2192:plan.md`.
