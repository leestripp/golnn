# Simulation and learning model · mixed populations

> Both species now start autonomous. Teacher paths survive only as source comments. Descriptions of supervised runs and schedules below refer to revision `4f5a7f3` and earlier.
[Run the simulation](../Readme.md) · [Read the measurements](../experiments/README.md) · [Research plan](../plan.md)

The central distinction is **who chooses the goal, who executes it, and who decides to eat**. A feeder can choose its own state while a teacher still supplies the direction used for movement training. At contact, a separate predictor decides whether to bite. A predator learns movement without a pursuit teacher, but the environment resolves contact automatically.

The [recovery runs](../experiments/recovery/README.md) use the voxel launcher with both teachers disabled. Teacher schedules below apply only when supervision is enabled. Headless benchmark defaults preserve the older controls.

## One tick

1. Apply any scheduled profile reversal, expose the previous tick’s sounds, age food, update regrowth and snapshot agent transforms.
2. Agents pay metabolism, credit the previous policy transition, sense the snapshot and choose a state. The state RNN advances once per tick. It preserves memory between ticks and truncates training at one transition.
3. Train feeder movement only when supervised. Apply thrust, drag, wall limits and contact resolution. Settle energy costs and fatigue, then refresh spatial grids.
4. Resolve vegetation contacts, then witnessed bites, then predator contacts. Remove consumed food. Process deaths and births, rebuild agent grids, publish snapshots and write scheduled telemetry.

Agent updates run on persistent workers. Interactions and reproduction run serially in stable order. The GUI simulation thread uses a fixed 33 ms step with bounded catch-up. GTK renders independently.

## Senses

[Perception.h](../GameOfLifeNN/src/Perception.h) defines layout v6. The motor command has 61 channels. The network also reads a flattened 4×4 pose. State selection uses 23 inputs, including four bins each for energy, opponent distance and food distance. The remaining inputs cover context, hunger and plant traits.

| Observation | Default reach | Interpretation |
|---|---:|---|
| Opponent vision | 15 units | Predators for feeders. Feeders for predators. Both species sense their own kind as neighbours. |
| Food vision | 25 units | Nearest visible plant for feeders, meat for predators |
| Feeder friend vision | 10 units | Nearby feeders supply social context |
| Scent | 12 units | Strongest source in any direction. It can differ from the nearest visible item. |
| Hearing | 20 units | Previous tick, all directions. With alerts enabled feeders prioritize nearby bites over meals. |
| Taste and contact | Under 1 unit | Specific plant at contact, or automatic predator interaction |

Opponent and food vision are capped at half the world width. Vision spans 300 degrees with close awareness inside one unit. Smell and hearing are omnidirectional. The origin is a valid location. For motor input, directions and velocity use body coordinates, heading stays absolute, distances use their sensor scales and pose translation uses half the world width. Physical coordinates remain in world units.

## State and movement

[BrainCatalog.h](../GameOfLifeNN/src/BrainCatalog.h) defines the standard tiers. Each agent has its own parameters.

| Tier | Motor hidden layers | State hidden units |
|---|---|---:|
| Small | 3 × 32 | 12 |
| Medium | 4 × 48 | 24 |
| Large | 5 × 64 | 32 |

The GUI uses mixed batches by default. After applying the population cap, the simulation rounds the requested predator share to the nearest whole agent. It divides each species among the three catalog tiers with counts differing by at most one. Seeded shuffles allocate remainders and randomize processing order. Manual single-tier spawns and single-tier benchmarks retain the original per-agent predator draw. Each child inherits its parent’s tier. Reproduction never rebalances the population. The small brain’s 108 hidden neurons are included in body metabolism. Both species pay 0.00002 energy per tick for each additional catalog hidden neuron across both networks. This experimental rate adds 0.00216 for medium and 0.00488 for large brains, independently of group savings and movement. Custom test brains retain flat costs. History records `energy_per_extra_neuron`. Use `--flat-metabolism` for historical comparisons.

The feeder state teacher chooses FLEE for a visible predator, HUNT for visible food below 90% of reproduction energy when safe, otherwise ROAM. The predator teacher always chooses ROAM. The other available states are IDLE, REST, GRAZE, EXPLORE and INVESTIGATE. State names alone establish neither a successful movement nor an intention.

With teachers enabled, after 300 ticks founders increase autonomy over 2,000 ticks. Autonomy controls the probability of leaving the teacher and scales down state supervision. On that path, 5% of choices use uniform exploration by default. Other choices use the sampled state policy with energy learning enabled. Offspring inherit autonomy. A zero ramp keeps new founders teacher-controlled.

During supervision the feeder state input includes teacher-goal alignment. After selection, the movement goal reflects the chosen state and boundary context. Feeder motor training continues even at 100% state autonomy. Neither teacher distinguishes plants by nutrition. Predators have zero teacher-goal channels and no supervised motor target.

The movement network produces three translation components and four quaternion residuals. Adding one to the scalar quaternion component anchors a zero command at identity. Translation is limited to one world unit per tick.

Both species start with zero angular velocity. At each tick the shortest body-local rotation requested by the network drives angular acceleration. Drag removes 10% of existing angular velocity per tick with no turn input. The combined change, including braking, is capped at 0.5°/tick² and total angular speed at 5°/tick. The applied orientation feeds back into the motor network. Earlier histories without angular settings used direct rotations.

Translation now carries the previous accepted world-space velocity into the next tick. Combined motor and visual commands supply thrust up to 0.05 units/tick². Drag removes 5% of velocity per tick and the total velocity change is capped at 0.05 units/tick². Hard walls can stop the outward component immediately. The tank charges active effort before obstruction. The legacy flat control charges accepted distance. History records `linear_inertia`, `max_linear_acceleration` and `linear_drag`. Historical isolated diagnostics retain direct displacement. Use `--instant-translation` in the benchmark for that control.

A zero-initialized trainable linear path connects the command to all seven outputs. Predator Gaussian exploration uses standard deviations 0.10 for translation and 0.02 for rotation. Training batches accumulate over 30 ticks, with the last sampled action credited before the update.

## Energy and reproduction

Defaults are defined in [SimulationConfig.h](../GameOfLifeNN/src/SimulationConfig.h), [Agent.h](../GameOfLifeNN/src/Agent.h) and [Simulation.h](../GameOfLifeNN/src/Simulation.h).

| Quantity | Feeders | Predators |
|---|---:|---:|
| Starting energy | 100 | 150 |
| Reproduction requirement | 55 committed offspring energy | 65 committed offspring energy |
| Healthy reserve | 165 | 195 |
| Basal cost per tick | 0.02 before group savings | 0.03 |
| Full thrust per tick in the voxel GUI | 0.02 | 0.025 |
| Shared fatigue capacity / recovery per tick | 1 / 0.01 | 1 / 0.01 |
| Flat propulsion cost per accepted unit in the headless control | 0.02 | 0.02 |

Hunger is the fractional shortfall from healthy reserve, clamped to [0, 1]. Intake left over after filling the available reserves is discarded and costs 25% of the excess. Nearby feeders within three units reduce body metabolic loss with distance-weighted contributions, up to 15% across six full-strength neighbours. There is no reward for staying near friends.

Both species fill adult reserves first, then commit surplus to one offspring. A founding feeder needs 120 additional energy plus upkeep to fund its first birth. A founding predator needs 110 plus upkeep. The bite predictor counts energy newly committed to offspring as part of the observed bite outcome. A full offspring reserve waits for an available population slot. Committed energy cannot pay metabolism and is lost on death. The newborn receives 55 for feeders or 65 for predators with an empty offspring reserve. The parent retains its adult energy. The previous-energy reference is reduced by the committed amount at deposit so learning sees the meal once. Spending those funds at birth makes no further reward adjustment. Adult hunger still depends only on adult energy.

Use `--legacy-feeder-birth` or `GOLNN_FEEDER_BIRTH=legacy` for the original feeder split at 110. The benchmark flag `--legacy-predator-birth` or GUI `GOLNN_PREDATOR_BIRTH=legacy` restores the old equal split at 130, including immediate reproduction by founders. The default is `surplus`. Agents die at zero energy or when age exceeds 5,000 ticks. Deaths never spawn food. In voxel worlds both species return their remaining minerals to local organic matter for decomposition. Legacy worlds have no mineral pool.

For autonomous state choices and sampled predator movement, the one-step reward is the energy change adjusted for offspring transfers, divided by 50 and clipped to [−1, 1]. Subtracting the running baseline and clipping again gives the advantage for REINFORCE. Independent random state exploration receives no policy credit. An agent removed before the next tick cannot perform that next update.

Each policy keeps its own eligibility trace. Every tick multiplies prior gradients by 0.9 and adds the current sampled action’s negative log-probability gradient. The update scales that trace by 0.1 times the energy advantage and the existing reward learning rate. An action ten ticks further back receives about 35% of the latest action’s weight. The normalization reduces the immediate contribution too. Teacher and independent exploration decisions never enter the state trace. The recurrent gradient still spans one transition.

Traces survive optimizer updates, start empty on birth and clear when learning is toggled. CSV histories record `energy_trace_decay`. Zero restores direct one-step credit (`--one-step-credit` in the benchmark).

## Plants and learning from neighbours

The GUI seeds 300 plants in voxel mode or 150 in the legacy environment across the full cube at startup only. It splits space into equal-volume cells with one random plant per cell, independently of agent positions. Ordinary spawns have a 25% toxicity probability. In [voxel worlds](voxel-world.md#plant-patches), seeds disperse locally under uniform lighting. The older manual and legacy 75% propagation attempt places new plants within one unit of an existing plant of the same type when possible. Every 30 ticks, adaptive regrowth requests the shortfall from two beneficial plants per feeder in legacy adaptive mode plus plants eaten since the last check. Ordinary spawns remain mixed and capped at 50 per check. When no beneficial plants remain and feeders are alive, emergency regrowth requests two beneficial plants immediately. Both paths respect the total food cap. The target is a replenishment goal, not a guaranteed supply. All food, including meat, spoils after 1,800 ticks. Zero disables spoilage. Runtime changes preserve ages.

A seeded permutation assigns two visual profiles, (0.85, 0.15) and (0.15, 0.85). Individual taste varies by up to 0.08 in opposite directions on the two channels. Odour loses contrast with distance and is rounded to tenths. The renderer shows nutritional outcomes to people. The feeder receives the traits. A reversal swaps their association with nutrition for existing and future plants without resetting learning.

[FoodPolicy.h](../GameOfLifeNN/src/FoodPolicy.h) holds two learned weights. Founders start at zero and accept either taste with probability 0.5. The predictor computes a dot product between weights and taste. Acceptance is the logistic function of four times that prediction. Refused plants stay available. Each contact is a new opportunity, and a feeder may encounter multiple plants in one tick.

A beneficial bite supplies 50 energy before reserve limits. A toxic bite removes 25. The predictor updates from the difference between the measured normalized bite outcome and its prediction. This immediate update is separate from next-tick state and predator movement credit.

A feeder can observe the last bite of each of the three nearest eligible feeders within 10 units. It must see the diner and see and smell the plant. It associates its own estimate of the odour with the measured energy change. The default social update uses 10% of the personal rate, distributed over the following 30 ticks. Observers receive no energy, private decisions or teacher targets. Only the food predictor receives this direct update. The motor network sees its centred estimates for the current visual and odour profiles. A separate 30-tick memory supplies the nearest eligible diner’s bite location relative to the observer and the signed energy change. The offset rotates into the observer’s frame and fades alongside the outcome. A new sighting replaces the remembered site. No direction, throttle or reward is prescribed. This uses measured energy change as a proxy for visible condition. Earlier v5 runs have a different input shape, so matching seeds alone cannot reproduce their initial weights or world. Children inherit its weights without pending traces.

Predators automatically interact in order of priority with a feeder, then meat. Predators cannot feed on each other. A hit debits prey by 5 energy and supplies 5 by default before reserve limits. Set `--hit-gain` or `GOLNN_HIT_GAIN` from 0 to 5 to change the predator's gross intake independently. Even zero allows contact attacks. Minerals are tracked separately and still transfer. The final hit can debit more than remaining prey energy. This is a diagnostic comparison, not a closed caloric budget. Explicitly supplied meat still provides 50 in isolated tests. The predation counter counts hits on feeders. A hit need not kill its target.

## Visual steering in autonomous feeders

The [two-weight pilot](../experiments/sensor-motion/lifetime.md) is integrated as a separate translation contribution in the [full ecosystem test](../experiments/live-motion/README.md). Each feeder starts with two zero weights. A seeded pair of independent Gaussian perturbations (standard deviation 0.2) persists for 60 actions. The dot product of perturbed weights with the last tick’s two visual traits scales the current body-local bearing. When the nearest plant changes, the profile can lag by a tick. No past profile or no current bearing means no added translation. The combined action goes through the normal speed cap, boundary handling and energy charge. The original motor policy still receives credit for its own unshifted sample.

Each completed window uses the sum of normalized, clipped energy deltas, excluding transfers to offspring. Subtract the prior running baseline, update that baseline by 10% of the difference and add 0.1 times the difference times each standard normal draw to its weight, bounded to ±1. There is no proximity reward or prescribed sign. Offspring inherit only the learned weights. The exploration control retains the perturbations without learning these weights. Turning off energy learning clears pending credit and freezes learned values while retaining exploration. Predators and teacher-steered feeders bypass the feature.

History records `visual_motion`, `mean_visual_weight_x` and `mean_visual_weight_y`. The two coefficients refer to plant appearance channels, not spatial axes. Interpret alongside the profile mapping for each seed.

## Opponent response

With teachers off, both species can learn an additional signed scalar on the nearest visible opponent’s body-local bearing. This scalar starts at zero with a separate seeded exploration stream. It adds to the other movement commands before the existing speed, inertia, drag and wall constraints. No automatic state change is involved.

The first sighting opens a 60-action exploration window. When enabled, the standard opponent learner accumulates energy returns until the end. With incremental opponent credit, each next-tick reward changes the weight by 0.1 times the sampled noise times the reward less the previous baseline per tick, scaled by recent visibility. Visibility sets this factor to one. It decays by 0.9 per unseen step until the window closes. Weights stay in [−1,1]. The baseline updates once per completed window. Plant learning is unchanged. Both species use the same rule. A fatal blow can still end the victim's life before its own next update.

Bite alerts are sensory only. A bite emits a distinct call at the victim's position even on a fatal hit. On the next tick, feeders within hearing range receive the nearest call through the body-local sound direction and negative sound intensity with magnitude 1/(1 + squared distance). This sign distinguishes a call from an ordinary meal. It never changes the observer's reward, state or steering directly. The victim can hear its own call. Predators retain ordinary sound perception. Individual logs count feeder ticks hearing a call as `alert_ticks`.

CSV fields ending in `_opponent_weight` average current weights over each living species. Divide cumulative `_projected_distance` by `_sightings` for signed displacement per visible tick, or difference both counters before dividing for a time interval. This measures the animal’s own travel along the initial sight line. A positive value means toward the other animal. It does not include the other animal’s movement. `feeder_attacks` counts hits on feeders and `cannibal_attacks` remains zero for compatibility with older histories.

## Individual histories

The GUI opens a companion `.agents.csv` alongside each new population CSV.
Headless runs opt in with `--agent-log NEW_PATH` for a single sample.
IDs are unique within one run and survive storage compaction. The records
never enter perception, reward, mutation, RNG or simulation checksums.

- `founder` marks tick zero. `spawn` marks manually introduced agents and
  `birth` records the newborn's parent ID, generation, tier and inherited
  opponent weight. Parent zero denotes no simulated parent.
- `sample` records living agents at the population interval and at a final
  partial interval on normal shutdown. A newborn may also have a sample at
  its birth tick. Use the last row per ID for lifetime totals.
- Terminal events are `attack`, `plant`, `energy` (other reserve depletion)
  and `age` (lifespan exceeded). These describe the final step only.
- Positions are world units. dx, dy and dz are accepted displacement on the
  recorded tick. Difference cumulative travel to measure activity over an
  interval. Sightings count visible ticks. Divide cumulative projected travel
  by sightings to measure movement along the opponent bearing.
- Hits count attacks delivered by predators or received by feeders. Meals
  count meat for predators and plants for feeders. First sight and first
  and last hit use absolute tick numbers with zero meaning no event yet.
  Weight is the signed opponent response without exploration noise.
  Initial weight captures inheritance. Neither column measures the whole
  neural policy. No individual learning can be inferred from a first hit alone.

## Optional mutation of inherited responses

Both recurrent networks retain their existing 2% mutation chance and ±0.01
range. Additional mutation applies only at birth. Use GUI environment variable
`GOLNN_RESPONSE_MUTATION` or benchmark flag `--response-mutation` with
`baseline` (default, copy responses exactly), `standard` (2%, ±0.01)
or `broad` (10%, ±0.05). The probability is per weight. An independent
stream seeded from the child's seed draws symmetric uniform changes.
Selected weights are clipped to [−1, 1]. Both species mutate the opponent
response. Only feeders mutate both plant acceptance and both plant motion
weights. Brain tiers, parent weights and learning rules are unchanged.
See the [matched pilot](../experiments/mutation/README.md).


### Reproduction telemetry

Population CSV fields `feeder_birth`, `predator_birth` and `predator_hit_gain` identify the mechanics.
`hit_intake` and `meat_intake` are cumulative gross inputs before losses.
`offspring_reserve` is the current total committed by all living agents.
The individual history field of the same name records each animal's balance.

## Agent contacts

All species share radius 0.45. Set `GOLNN_AGENT_RADIUS` in the GUI or
`--agent-radius` in the benchmark. Zero restores point agents. Use a radius
below 0.5 to keep separated bodies within the existing strict one-unit
attack radius. The spheres are physics proxies. The renderer is unchanged.

After parallel motion and before charging movement or resolving meals, a
serial solver queries a separate local grid. The first pass checks swept
relative paths, including fast head-on crossings. It splits corrections
equally along the contact normal, preserving tangential displacement. At
walls the unblocked body takes up the remaining correction. Wall bounds
still apply to centres. Corrected transforms feed the movement network,
historical distance costs, contact queries and travel metrics. Spawn overlaps are
resolved before the next sensing phase without creating initial momentum.

The solver allows at most six passes per phase. Dense piles and worlds
too small to fit their inhabitants can retain overlap. The CSV counter
`contact_corrections` counts position corrections including repeat passes
and spawn adjustments. It is not a count of unique encounters. No extra
reward, damage, recovery timer, attack limit or species preference is added.

### Predator movement cost experiments

In the flat control both species pay 0.02 per unit of accepted displacement.
The headless flag `--predator-movement-multiplier FACTOR` and GUI variable
`GOLNN_PREDATOR_MOVEMENT_MULTIPLIER` scale only the predator's rate.
Use finite nonnegative values. The benchmark defaults to 1. With fatigue enabled this rate also affects available thrust.
Both rates are recorded via `movement_energy_cost_per_unit` and
`predator_movement_multiplier`. In flat mode this is a linear distance charge. It does
not separate active thrust from coasting or displacement caused by contact.

The earlier swimming model is available in the GUI with `GOLNN_THRUST_COST=0 GOLNN_SWIM_COST=1`. Benchmark runs opt in
with `--swim-cost`. For previous speed u and current speed v, charge the
same rate and species multiplier times
`max(0, (v² − u²)/2 + 0.05 v³) / 0.0125` per tick. Use the smaller of
wall-clamped speed and final displacement so a push cannot increase
this tick's bill. Mass is one for both species. At 0.5 units/tick the
steady charge matches flat propulsion. Default passive deceleration
covers resistance. This is a speed-based estimate, with no separate
turning penalty. The original linear drag integrator is unchanged.
Agent logs report cumulative propulsion energy in `propulsion`.

### Autonomous motor credit audit

Individual logs count eligible movement policy updates in `motor_credits`.
`positive_credits` counts updates with positive advantage. The cumulative
`positive_advantage` and `negative_advantage` fields sum the respective
signed advantages after baseline subtraction and clipping, before the
common learning rate. Use the latest row per life, including deaths.
These measure the scalar signal, not gradient magnitude or the separate
60-tick directional learner. A fatal contact can end a life before the
next tick credits the action.

With teachers off, seed 3292227156 reproduced all shared history fields
through tick 1500. Per 1000 movement credits, feeders accumulated +5.44
and −6.05 versus predators +7.63 and −5.66. At tick 1000 the cumulative
positive figures were 6.93 and 4.32 respectively. This is one trajectory.

### Recent intake penalty

Voxel GUI runs track 100 units of recent intake per animal. Use
`GOLNN_INTAKE_CAPACITY` or benchmark `--intake-capacity` to adjust.
Zero disables this layer and remains the headless default. Load falls by
one per tick. Positive intake from plants, attacks and meat fills remaining
space. Overflow is discarded and costs 25% of its energy. The portion that
fits enters the existing reserve calculation immediately. Toxic bites
retain their direct penalty. Birth leaves the parent's load intact and
newborns start empty. The individual log records current `intake_load`
and cumulative `overload_cost`. Attack eligibility is unchanged.

### Shared thrust and endurance

The voxel GUI uses the same motor law for both species. At stock acceleration,
effort is the magnitude of the capped translation command after scaling for
fatigue and low reserves, before drag, speed limits, walls or contact. The
thrust charge scales with configured acceleration relative to 0.05. A push
against a wall still costs energy. Coasting has zero propulsion charge.
At full thrust feeders pay 0.02 and predators 0.025 per tick. Both still
pay their existing basal and brain costs. This is a metabolic approximation.

Each tick adds propulsion cost to fatigue and removes 0.01, bounded between
zero and capacity (1). The available thrust fraction is
`(1 - fatigue / capacity) * clamp(energy / 30, 0, 1)`. There is no pursuit
trigger. Recovery never restores spent calories. Birth starts a fresh
offspring with zero fatigue. The older predator-only endurance comparison
uses recovery 0.04 and is superseded by positive shared endurance.

Individual logs include current `fatigue`, cumulative `visible_propulsion`
and cumulative available `visible_thrust_fraction` while an opponent was
visible. Divide the cumulative values by sightings for averages. These
include visible opponents regardless of movement direction.
