# GameOfLifeNN learning plan

Can tiny agents learn to preserve energy from sensory experience, survive and sustain a population across generations? Keep hunger and satiation as shared senses. Use energy change as the only reward. Keep teacher supervision separate from evidence of autonomous learning. Never steer predators toward prey or expose toxicity labels.

## Completed foundation

- [x] M0–M3. Seeded configuration, checksums, tests, headless benchmarks, spatial grids, persistent workers, standardized brain tiers and batched CPU training.
- [x] M4–M5. Ecology telemetry, bounded regrowth, vegetation patches, spoilage, vision, scent, hearing, motion, hunger and social context.
- [x] M6. Teacher handover, inherited mutated policies, one-step energy feedback, shared propulsion costs and unsupervised predator movement.
- [x] M7–M8. Independent simulation and rendering, immutable snapshots, instanced OpenGL and Wayland Vulkan.
- [x] Completed three separate 15,000-tick studies. All runs ended extinct in the [initial matrix](experiments/predator-policy/analysis-15000.md) (120), [propulsion follow-up](experiments/predator-policy/analysis-propulsion-15000.md) (40) and [hunger study](experiments/predator-policy/analysis-hunger-15000.md) (40). Keep mechanics and CSVs separate. Learned hunting and sustained survival remain unproven.

The full previous roadmap and research notes are available with `git show 9cf2192:plan.md`. Deferred work is grouped below.

## P0 · Correct the learning loop

- [x] Advance the state RNN once per tick, including teacher and exploration ticks. Credit the actual decision with its preceding hidden state. Apply batch updates after the final action receives credit.
- [x] Preserve environmental gains and losses when a parent transfers energy. Start offspring with clean memory, gradients and pending credit.
- [x] Convert feeder translation and turn targets to body coordinates. Reuse the target buffer. Leave predator targets zero.
- [x] Add a stochastic control with reward gradients disabled. Compare `sampled_control,learning_only` in tools/ab_experiment.py using a fresh output path. Both retain identical teacher schedules and disable thermoregulation.
- [x] Test recurrent credit, rotated poses, energy accounting and matched sampling. Release CTest passed all 10 suites. A 400-tick seed-42 runner check ended with 50 agents in both arms. This checks execution only.
- [x] Handle detections at the origin, synchronize bounded newborn poses and prevent further actions after lethal interactions. Test origin detection, counterattacks and birth bounds.
- [ ] Audit terminal credit for deaths before the next tick. Separate feeder attacks from cannibalism in telemetry.
- [ ] Isolate feeder teacher-goal inputs during autonomous evaluation. Report teacher exposure separately.

## P1 · Measure individual learning before scaling up

- [x] Test feeder steering across unseen poses with frozen motor weights. [Motor diagnostic](experiments/motor/README.md) records all three builds and the one-seed world check. Predator viability remains unresolved.
- [ ] Compare multiple matched seeds, including a frozen reward control. Measure predator feeding separately from cannibalism and evaluate feeder behaviour without teacher goals.

- [x] Shorten opponent, food, scent and hearing ranges to 15, 25, 12 and 20. Seed 42 diagnostic (100 agents, 50 plants, world 100, 4,500 ticks) saw 33 plants eaten versus 8 previously, but only 18 feeders versus 24 and zero predators in both. No survival benefit demonstrated.

- [x] Save GUI population, state, energy, settings and seed history automatically at startup, every 100 ticks and on normal exit.

- [ ] Build a controlled single-agent task. Compare initial and trained policies with weights frozen on unseen worlds. Hold sampling, initial reserves, food placement and action costs constant. Separate online learning from inheritance and selection.
- [ ] Log cumulative environmental energy change, time to first gain, survival time, state occupancy, activation saturation and gradient norms. Check numerical gradients and scalar/batched determinism.
- [ ] Compare one-step recurrent training with short truncated backpropagation through time. Test a task where a previous observation must inform a later choice.
- [ ] Separately compare one-step reward with bounded discounted returns or eligibility traces for state and movement. Test delayed gains, delayed losses, terminal flush and memory cost.

## P2 · Predict reward and risk

- [ ] Add a small critic predicting future energy return. Measure held-out prediction error and compare actor–critic updates with the running baseline.
- [ ] Predict gains and losses separately. Estimate downside risk and prediction uncertainty independently. Test equal-mean opportunities with different loss distributions at different reserves. Leave risk preference to the policy.
- [ ] Test body-relative senses, explicit presence flags, scent and sound changes, closing speed, relative velocity, previous command and accepted displacement. Ablate one change at a time.
- [x] Replace identical plants with seeded visual, odor and taste profiles. Learn bite acceptance from personal energy outcomes and nearest visible feeding neighbours. Record refusals and witnessed meals.
- [x] Run the [paired reversal pilot](experiments/food-learning/README.md). Both arms accepted most toxic contacts in the final window. A social advantage is unproven.
- [ ] Preregister a multi-seed comparison with per-agent preference tracking to distinguish within-lifetime adaptation from selection and repeated contact.

## P3 · Test population viability

- [x] Archive the [v0.10.0 stock baseline](experiments/food-learning/stock-1073256351.md). At tick 10,394, 904 feeders remained. Predator extinction and the cause of clustering remain open issues.

- [ ] Before each full study, freeze the hypothesis, code revision, settings, seeds, horizon, primary metric, analysis and failure criteria. Save a run manifest and reject incompatible resumes. Report negative findings without tuning rules to obtain a desired outcome.
- [ ] Compare matched seeds across held-out ecosystems. Track extinction times by species, births, lineage persistence, energy, food encounters and cohesion over time. Report paired uncertainty and retain extinct runs.
- [ ] Isolate inheritance, mutation and individual learning. Add reproducible checkpoints including RNGs, world, policies, memory and pending updates.

## Deferred experiments and engineering

- [ ] Evaluate exploration annealing, pooled experience, crossover, bounded heritable learning settings and [sensor attention](docs/sensors-as-attention.md) in separate studies.
- [ ] Profile allocations and CPU hot paths, expand grid and thread stress tests, validate renderer lifecycle and timing, and assess optional M9 GPU compute only if profiling justifies it. Preserve the deterministic CPU reference.
