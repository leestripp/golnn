# GameOfLifeNN research plan

## Current baseline

- [x] Add uniform illumination, static thermal patches, normalized nutrient patches and local seed dispersal. Use memory guards for food and agents. See [plant patches](docs/voxel-world.md#plant-patches). Earlier recoveries used the previous environment.
- [x] Measure [60,000 ticks in the new environment](experiments/long-run.md). Both species survived and ranges narrowed in each third without reaching the memory guard.
- [ ] Review feedback before starting new experiments. Keep the current model fixed for independent confirmation.
- [x] Archive [two teacher-free recoveries](experiments/recovery/README.md) under shared fatigue. Both reached 31 feeders and 609 predators at sampled lows. The surviving brain tiers differed.
- [ ] Keep settings fixed for confirmation. Preselect unseen seeds, a common endpoint and recovery criteria. Retain extinctions. Compare equal pricing against a 25% predator premium separately from learning changes.

## Shared endurance

- [x] [Audit predator movement costs](experiments/endurance/README.md), then price active thrust for both species with shared fatigue and a 25% predator premium. Keep prior swimming controls. Attack deaths declined in two of three matched pairs.
- [ ] Measure how often a feeder breaks contact with the same pursuer and how long before it is caught again.
## Opponent learning timing

- [x] [Audit pursuit and escape credit](experiments/opponent-credit/README.md) by replaying three controls with individual histories every tick. Separate inheritance from within-life weight changes and count unfinished windows at death.
- [x] Test [incremental opponent credit and one-tick bite alerts](experiments/bite-alert/README.md) separately and together. Combined hit rates rose in all three seeds. Keep negative results and independent controls.
- [ ] Measure responses after nearby bites separately from hearing one's own attack. Compare with matched encounters at fixed predator policies.

- [x] Run [12 matched window tests](experiments/escape-window/README.md). Shared shorter windows lowered hits but did not consistently improve avoidance. Keep 60 ticks.
- [ ] Separate exploration duration from credit timing. Measure first-contact separation and damage with common starting poses and frozen opponent policies.

## Overeating and energy accounting

- [x] Compare [recent intake penalties](experiments/overeating/README.md) across both species. Age and breeding remain unchanged.
- [x] Remove edible carcasses. Recycle remaining minerals locally for either species. Verify a lethal hit, no second meal, mineral balance and decomposition.

## Autonomous reinforcement

- [x] Remove the [rejected cooldown](experiments/attack-recovery/README.md). Do not impose actions or delays to steer population outcomes.
- [x] Record autonomous motor advantages by individual and check equal energy changes for both species. Replayed seed 3292227156 through tick 1500 with matching population history.
- [ ] Compare credit across seeds and quantify repeat contacts. Audit the automatic attack decision separately from learned steering.

## Starting predator share

- [x] Compare [10, 5 and 2 predators per 100](experiments/starting-share/README.md). Two delayed the decline across three seeds, with fewer good bites per feeder tick. Keep 10% as the control.
- [ ] Measure repeat hits per encounter and realized energy credit by species. Separate automatic contact damage from policy learning in a matched control.

## Predator energetics

- [x] Run the [movement cost pilot](experiments/predator-movement/README.md) with unchanged speed limits. Compare births, travel and exposure-adjusted hits. The 4× birth reduction prediction failed. Keep 1× for that historical control.
- [x] Implement unit-mass swimming costs with kinetic energy and cubic cruise power. Preserve flat controls and record actual spending.
- [x] Raise legacy adaptive supply to two beneficial plants per feeder. Keep voxel growth local, increase tank capacity to 2,000 and growth to .044.
- [x] Run the [paired supply and propulsion pilot](experiments/swim-food/README.md). Check intake per feeder tick and attacks per predator tick. All three supply pairs had more beneficial bites per feeder tick. Swimming alone increased hit rates in all three. Keep digestion separate.
- [x] Check plant-only controls. Even an unseeded tank produced 44 plants before tick zero.
- [x] Leave seeds out. Compare 8,000, 10,000 and 12,000 dissolved nutrient units. Use the modest +25% setting for the next interactive tank.

## Physical contact

- [x] Add equal-radius, non-steering sphere contacts for both species. Verify separation, walls, fast crossings, contact feeding, movement accounting and deterministic replay. Run the [paired collision pilot](experiments/collisions/README.md) before considering attack recovery. The three pairs showed more hits with collisions. Measure contact duration and hits per encounter next.
## Voxel startup supply

- [x] Advance voxel growth and food decay alone by 750 ticks before GUI tick zero. Compare beneficial plant supply through tick 800 with the same 300-plant cold start and seed 4211582796. Keep agent state and normal environmental rates unchanged. At tick 800 the warmed run had 571 beneficial plants versus 27 without warmup. Check for cap saturation.

- [x] Increase the default mature plants from 150 to 300 in voxel GUI runs. Seed 4211582796 had 24 beneficial plants left at tick 700 before the first sampled maturation at tick 800. Compare minimum beneficial supply through tick 800 on the same seed with teachers off. Keep later growth and dissolved nutrients fixed. The added plants import 150 mineral units. Preserve explicit counts including zero.
## Feeder reproduction

- [x] Fund a 55-energy newborn only from surplus above 165 adult energy. Keep the parent’s reserves intact, inherit policies, and credit stored nutrition once. Preserve the old split as a separate control.
- [x] Test accounting, reserve limits, learning and newborn state. Run the [matched teacher-free comparison](experiments/feeder-birth/README.md) with predator settings fixed. Track births and 100-tick parent and child survival. Births declined in all three pairs. Survival benefit remains uncertain.
- [x] Launch a fresh teacher-free voxel observation (seed 4211582796) with both species using surplus funding and separate population and individual histories.

## Predator reproduction and feeding

- [x] Replace automatic predator splitting at 130 with a surplus-funded birth. Keep 150 founder energy, 195 adult reserve, 65 newborn energy and existing feeder reproduction. Only surplus funds one offspring at a time. Respect the cap, discard excess with the existing penalty, clear the newborn reserve and exclude transfers from learning. Preserve legacy splitting as a control.
- [x] Verify conservation at birth, learning credit, fullness, cap handling, inherited weights, fixed feeder damage and reduced intake including zero. Log birth mode, hit intake, meat intake and offspring reserves.
- [x] Run the [frozen comparison](experiments/predator-intake/README.md) after tests. Compare old reproduction with revised reproduction first, then vary hit intake alone. At 5 per hit, mean predator births fell from 68.7 to 13.3 by tick 1,200. Long-term persistence remains open.
- [ ] Separately investigate learned hunger modulation, attack choice and digestion. Keep contact automatic for this pilot. Do not hard-code hunger-driven pursuit.

## v0.12 direction — living environment
[Launch controls and model assumptions](docs/voxel-world.md) · [Verification](experiments/voxel-smoke/README.md)

Build an opt-in voxel tank alongside the v0.11 adaptive and fixed controls. Keep movement continuous, teachers and neural inputs unchanged. Defer predator tuning. A world must run with zero agents. Success means a reproducible, measurable nutrient cycle even if populations collapse.

1. [x] **World and controls.** Use a bounded cubic array indexed by clamped world coordinates. Start at 20 cells per axis (8,000 total). Set resolution, total dissolved nutrient mass and initial mature plant count independently at launch. Record settings and separate imported biomass from dissolved mass. Keep the old modes available.
2. [x] **Climate and transport.** Define light down the Y axis, a bottom-to-surface temperature gradient and a smooth growth response. Exchange dissolved nutrients between six neighbours with closed walls, a stable explicit step and reusable scratch. Verify corners, symmetry, mass conservation and nonnegative concentrations.
3. [x] **Local growth.** Withdraw local nutrients into immature biomass. Release mature plants inside their own cell with existing seed-dependent traits and toxicity. Respect food caps, return expired matter and disable population-demand and emergency spawns in this mode. Test no light, cold, no nutrients, no agents and full capacity.
4. [x] **Recycling.** Track mineral mass separately from calories. Account for consumed plants, excretion, predation, reproduction, death, meat and decomposition without crediting the same mass twice. Check total mass over time, including the last death. Explicit manual spawns are imports.
5. [x] **Observation.** Record pool totals, growth and configuration in headless and GUI histories. Provide adjustable launch controls with documented ranges. Verify identical seeded replay across worker counts and unchanged legacy control runs.
6. [ ] **Interactive inspection follow-up.** Add a GTK setup panel, labelled presets and explicit new-run action with separate history. Show a selectable depth slice for temperature, light, nutrients, decomposing matter and growth via immutable snapshots. Avoid resetting agents during a live settings edit.
7. [ ] **Ecology study.** Before running, freeze revision, seeds, duration, capacity, settings, baseline and criteria. First measure plant-only turnover and drift, then feeders alone, then both species. Vary nutrient supply, starting plants and resolution separately. Record time to extinction, variability, sustained biomass, spatial access and cap saturation. Reserve unseen seeds for confirmation. Report failures. Do not select rules to force survival.
8. [ ] **Later experiments.** Evaluate full plant lifecycles, seasonal temperature, currents, oxygen and plant species independently. Add neutral local sensors only after validating the environment. Keep digestion and encounter energy accounting as separate studies.

See the [current handoff](HANDOFF.md) for the latest observation and reproduction commands.

- [ ] Audit last-hit transfers against remaining prey energy and measure escape after contact.
- [x] Count beneficial plants for adaptive and emergency regrowth, then increase predator basal cost to 0.03. [Paired pilot](experiments/food-metabolism/README.md) showed higher intake but no average predator reduction at tick 1,200.
- [x] Remove predator cannibalism and fallback prey sensing. [Four matched seeds](experiments/no-cannibalism/README.md) had more feeders at tick 1,200. Long-term coexistence remains open.
- [ ] Optional legacy control. Compare the legacy predator starting reserve with a below-threshold start, holding metabolism and learning fixed. Record first births, hits per feeder and time to extinction. Freeze settings before running.

**Next question.** Can the feeder results be repeated across seeds, and which parts depend on supervision, personal experience, social learning or inheritance?

Keep the current [model](docs/model.md) as the reference. Use sensory information and energy outcomes throughout. Keep predator pursuit free of teacher steering, plant labels out of teacher decisions and grouping free of neighbour-following rewards.

## Learned directional responses
- [x] Test bounded mutations of inherited opponent and plant weights in [nine matched runs](experiments/mutation/README.md). Keep the exact-copy response baseline pending replication.

- [x] Add lifetime travel, parentage, starting and current opponent weights, first sightings and hits, meals and terminal events. [Paired pilot](experiments/individual-motion/README.md).
- [ ] Isolate inherited opponent responses from within-life training using separate controls. Distinguish predator changes from feeder changes.

- [x] Phase 1. Give each species a signed, energy-trained response to the nearest visible member of the other species. Combine it with existing motor signals before physics. Compare actual movement against matched exploration and distinguish feeder attacks from cannibalism. The [four-seed pilot](experiments/opponent-motion/README.md) found opposite signed movement in all four worlds. Predator numbers rose sharply and cannibalism dominated hits.
- [ ] Measure escape after first contact and longer-term coexistence separately from movement direction.
- [x] Retire the planned meat response study. Deaths recycle minerals directly.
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
