# golnn v0.10.1

> **Core experiment:** Determine whether agents can learn behavior from sensors and energy preservation—not by programmatically forcing the behavior we want to observe. Hunger and satiation are valid shared sensory/energy features for both predators and prey. Teacher rules are supervision/baselines, never evidence of autonomous learning. Freeze hypotheses and settings before full experiments, and report negative results; never tune rules after seeing outcomes merely to obtain survival, pursuit, feeding, flocking, or another preferred behavior.


This project is an Artificial Life (A-Life) simulation built in C++23 and OpenGL. It features a 3D world where autonomous agents, controlled by evolving Recurrent Neural Networks (RNNs), compete for resources, reproduce, and adapt over generations. The goal is to observe emergent complex behaviors, such as flocking, pursuit-evasion, and population dynamics, from a set of simple rules and the process of natural selection.

The application uses `gtkmm-4.0` for the windowing and UI components, and a custom OpenGL widget for rendering the 3D scene.

## v0.10.0 experimental baseline

In the [untouched stock run](experiments/food-learning/stock-1073256351.md), 904 feeders remained at tick 10,394. Toxic contact acceptance fell from 44.7% in the first 1,000 ticks to 25.8% after tick 5,000. All predators were gone by tick 4,800. This single run leaves the contribution of social learning and the cause of clustering open.

## Key Features

*   **3D Environment:** A bounded 3D world rendered with modern OpenGL and GLSL shaders.
*   **Evolving Agents:** Agents' "brains" are neural networks that are passed down to offspring with slight mutations, allowing for evolution over time.
*   **Dual-Brain Architecture:** Each agent has two distinct RNNs for decision-making:
    *   `ls3DRNN`: A custom RNN that controls 3D movement and orientation. Its hidden state is the agent's 4x4 transformation matrix.
    *   `lsRNN`: A standard RNN that learns to select among `IDLE`, `ROAM`, `HUNT`, `FLEE`, `REST`, `GRAZE`, `EXPLORE`, and `INVESTIGATE`.
*   **Propagating Food Patches:** Vegetation spreads locally from existing plants while new patches continue to appear elsewhere, creating feeding hotspots without scripting agent behavior. Cluster probability and radius are configurable; meat remains at death locations.
*   **Teacher-to-Autonomous Behavior:** Agents begin with teacher guidance, then gradually choose their own states with bounded exploration. Teacher gradients fade, and offspring inherit mutated state policies and autonomy rather than starting with random state brains. Mean autonomy and new-state counts appear in the UI and CSV telemetry.
*   **Generic Energy-Outcome Learning:** Autonomous state choices and sampled predator movement actions receive one-step REINFORCE updates from the following normalized energy delta, with a running baseline. The reward contains no food-type or social labels. Predators have no pursuit/meat movement teacher or prey-dependent teacher state; feeders retain their generic vegetation/fleeing teacher. Both agent types use identity-anchored small rotations and translation magnitude as throttle, with a low flat energy charge for actual displacement so resting is cheaper throughout life. Both predators and feeders sense hunger in movement and state inputs; eating beyond healthy reserve wastes surplus and costs energy, so overeating can be discouraged through the same generic energy outcome.
*   **Beneficial and Toxic Vegetation:** Ordinary plant spawns are toxic 25% of the time by default. Beneficial plants add 50 energy and toxic plants remove 25, so toxic food can kill. Red and green show outcomes to human observers. Feeders sense two plant profiles whose nutritional meaning varies by seed. Both types share a grid and teacher rules.
*   **Emergent Thermoregulation Incentive:** Nearby feeders reduce one another's metabolic loss by a distance-weighted amount, capped at 15% across six full-warmth neighbours. There is no friend-count reward or neighbour-following movement target; grouping is physically advantageous but not scripted or guaranteed.
*   **Food Spoilage:** Every food item has a deterministic age and spoils after 1,800 ticks by default. A lifetime of zero disables decay; changing the lifetime preserves existing food ages.
*   **Live Experiment Panel:** A compact, dark right-side panel can pause the simulation and change energy-outcome learning, thermoregulation, new-spawn toxicity, and food lifetime without resetting learned policies. It reports cohesion, food outcomes, survival, autonomy, and state occupancy.
*   **Standardized Brain Tiers:** Small, medium, and large dual-brain architectures support mixed populations, inheritance, and exact scalar/batched execution. Press **1/2/3** to choose the brain size for newly spawned agents.
*   **Parallel Simulation:** A persistent CPU thread pool updates agents against an immutable start-of-tick world snapshot, with deterministic serial/parallel replay.
*   **Vulkan + OpenGL Rendering:** Native Vulkan/Wayland is the default, with depth-tested world-cube edges, food, and interpolated instanced-agent pipelines. OpenGL remains available as an automatic or explicit fallback. Both consume the same immutable float snapshots.
*   **Decoupled Instanced Rendering:** Simulation and GTK run independently. Immutable float snapshots feed one instanced agent draw call, direct food buffers, and smooth previous/current transform interpolation without world-lock contention.
*   **Adaptive Ecology:** Bounded vegetation regrowth responds to feeder population and consumption, with an emergency food floor and optional CSV telemetry. Live population and food statistics are shown in the GUI.
*   **Diverse Agent Types & Ecosystem:**
    *   **Feeders:** Blue agents that seek out plant-based food and flee from predators.
    *   **Predators:** Yellow agents that can consume feeder/predator prey and meat. Their existing senses supply prey/meat direction and distance, but pursuit must be learned from energy outcomes rather than copied from a steering teacher.
*   **Rich Versioned Senses:** A consolidated sensor pass supplies wide-field vision, omnidirectional scent/hearing, motion and heading, teacher-goal alignment, energy trends, food density, and boundary/threat proximity. The state brain receives a compact normalized subset. Both species see opponents within 15 world units and food within 25, capped at half the world width. Scent reaches 12 units and sound reaches 20. Feeder friend vision remains at 10. The four configurable ranges are recorded in GUI history.
*   **Complex Sensory Inputs:** Agents perceive their environment through a variety of sensors, providing input to their brains:
    *   Direction and distance to food/prey/threats.
    *   A boundary avoidance vector to prevent getting stuck on walls.
    *   Local agent density (friendly vs. hostile) to enable social behaviors.
*   **Teacher-Forced Learning:** Feeder movement and initial high-level states are guided by generic teacher algorithms (e.g., move towards vegetation when hungry). The teacher ignores the nutritional value of plants. Predator pursuit is deliberately **not** teacher-forced; predator movement uses a stochastic continuous policy trained by energy outcomes and inherited mutation.

## Plant recognition and neighbour learning

Perception v5 adds two visual and two scent channels to both networks (55 motor and 23 state inputs). Feeders see a profile on the closest visible plant and smell a less precise profile on the strongest scent. At contact, within one unit, the feeder samples a bite decision using that particular plant’s precise two-channel taste. Individual plants vary slightly. Declined plants remain available, so contact counts can include repeated offers.

A two-weight predictor starts at 50% acceptance for either profile. The probability is the logistic function of four times predicted normalized energy change. A bite updates the predictor from the actual energy difference, including any excess cost. Newborns inherit the predictor weights. No food label enters the predictor or the teacher.

Each feeder can observe the last bite of up to three nearest visible dining feeders within 10 units per tick. The plant must also be visible and within scent range. The observer pairs its own estimate of the odor with the diner's energy change. It applies 10% of the usual learning rate over 30 ticks. No energy changes hands. Pending observation updates stay with the observer. This teaches plant acceptance only. Predators retain their own movement learning. Disabling energy learning freezes food updates as well.

The GUI and CSV record declined contacts and witnessed meals. The benchmark accepts `--no-observation` to isolate personal learning and `--reverse-after N` to swap the profiles after N ticks, leaving nutrition and plant positions intact. Both profiles remain distinguishable in all runs. See the [reversal pilot](experiments/food-learning/README.md).

## Learning Model and Limits

The movement network receives body-relative directions and velocity, normalized distances and scaled position coordinates. The simulation keeps its original world-space pose and observations. A zero-initialized linear connection from every motor input channel to every output learns alongside the hidden layers. Both paths use the existing feeder supervision or predator energy gradient. Run `./build/golnn_motor` for the [isolated supervised steering test](experiments/motor/README.md).


The generic reward is `clamp((energy_now + energy_transferred_to_offspring - energy_before) / 50, -1, 1)` minus a slow running baseline. It includes metabolism, food, predation and the neighbourhood metabolic effect; no rule tells an agent that red food is bad or that staying with friends is good. Only credited policy actions receive updates. `energy_reward_learning = false` disables state and predator-movement policy gradients and restores argmax state selection, while reward telemetry remains available. Use `--sample-frozen-policy` to retain stochastic state selection with reward gradients off. Compare `--variants sampled_control,learning_only` with a new CSV in the experiment runner. Both arms retain teacher training. Predator action sampling stays enabled in the no-learning control so baseline and combined runs explore under the same mechanics.

This is deliberately a small **one-step policy learner**, not a claim of complete multi-step reinforcement learning. Predator movement is a seven-output continuous Gaussian policy (three translation and four quaternion values) with separate 0.1 translation and 0.02 rotation exploration standard deviations and clamped residual gradients. All movement quaternions are residuals anchored to identity, so zero rotation output preserves heading instead of normalizing into an arbitrary direction; feeder teacher targets subtract one from target quaternion w to use the same representation. Translation magnitude is the throttle for both types: each pays a flat 0.02 energy per world unit actually travelled after boundary clamping, with no free-start period. Both have 0.02/tick basal metabolism. Predation transfers 5 energy from prey to predator, while meat and vegetation provide 50. Both types sense `hunger = clamp(1 - energy / healthy_reserve, 0, 1)`. Healthy reserve is 1.5 times reproduction energy; surplus above it is discarded and costs 25% of the excess. This is shared physiology and perception, not a feeding controller or attack timer. The state RNN carries hidden memory across ticks and trains through one transition at a time. The previous action is credited on the next tick while its exact command and transform are retained for replay. Delayed credit assignment is limited. Feeder movement still has a generic food/fleeing teacher, but predators have no pursuit/meat target, no prey-dependent HUNT teacher, and zero teacher-goal channels. Their natural senses remain intact. A viable population is not evidence that food avoidance, hunting, or flocking has been learned. The closest supporting research result is [“Predator-prey survival pressure is sufficient to evolve swarming behaviors”](https://arxiv.org/abs/2308.12624), which found swarming under survival outcomes without a flocking reward; it motivates this design but does not establish the same result here.

Use `tools/ab_experiment.py` for matched-seed comparisons with energy learning and thermoregulation independently disabled. It reports toxic-versus-beneficial consumption, nearest-neighbour distance/cohesion, survival, population, spoilage, predation events, and meat consumption; raw per-run CSV output is optional. Live state occupancy is shown in the experiment panel and benchmark output. Discounted multi-step returns or an actor-critic baseline should be considered only if one-step learning cannot produce measurable improvement.

An initial short-horizon 20-seed, 3,000-tick comparison (80 runs) **under the previous pursuit-teacher model** found no clear learned grouping or toxic-food avoidance. Because the autonomy handover ends at tick 2,300, this covers only 700 ticks at full autonomy and cannot rule out longer-horizon learning. Combined versus baseline differed by -0.146 units in nearest-feeder distance, -0.57 percentage points in grouped feeders, and +1.34 points in toxic consumption; exploratory paired 95% confidence intervals included zero. Treat these as inconclusive historical measurements, not evidence about the new predator-policy mechanics. The fresh 15,000-tick baseline/combined matrix is recorded separately under `experiments/predator-policy/`.

The new predator-policy matrix completed 120 runs (15,000 ticks, 20 matched seeds per
baseline/combined variant, across small/medium/large tiers). **Every run ended extinct.**
Early predation and meat consumption occurred, and an integrated test proves that actual
predation produces the expected movement-policy gradient, but no tier showed sustained
learned hunting. Raw results and analysis are under `experiments/predator-policy/`. That result should not be described as successful predator learning. A separate identity-anchored rotation + flat propulsion-cost follow-up also ended extinct in all 40 small-tier runs, despite reducing measured turning to 5.07°/tick baseline and 7.43°/tick learning-only. Post-hoc food-value, food-floor, flee-radius, reproduction, and attack-cooldown pilots were rejected as outcome-driven tuning and removed from the evidence set. The frozen shared-hunger experiment completed 40 runs; all ended extinct. Food-outcome paired intervals included zero, so it is not evidence of learned survival or feeding. See `experiments/predator-policy/analysis-hunger-15000.md`.

Relevant `SimulationConfig` controls include `food_lifetime_ticks`, `toxic_vegetation_probability`, `toxic_vegetation_energy_penalty`, `vegetation_energy_gain`, `energy_reward_learning`, `energy_reward_learning_rate`, `movement_policy_translation_stddev`, `movement_policy_rotation_stddev`, `movement_energy_cost_per_unit`, `energy_reward_normalization`, `energy_reward_baseline_decay`, `feeder_group_energy_radius`, `feeder_group_max_energy_saving`, and `feeder_group_energy_neighbor_cap`. CSV telemetry includes toxic food counts/consumption, predation events, meat consumption, mean energy reward/advantage, and lifetime mean predator turn angle. The GUI and A/B output report predator turn in degrees per tick.

## Technology Stack

*   **Language:** C++23
*   **Graphics:** OpenGL, GLEW
*   **GUI:** gtkmm-4.0
*   **Math:** GLM (OpenGL Mathematics)
*   **Build System:** CMake

## Dependencies

To build this project, you will need the following libraries installed:

*   `gtkmm-4.0`
*   `sigc++-3.0`
*   `glew`
*   `glm`
*   `opengl`
*   `openal`

On a Debian/Ubuntu-based system, you can install them with:
```bash
sudo apt-get update
sudo apt-get install build-essential cmake pkg-config libgtkmm-4.0-dev libglew-dev libglm-dev libopenal-dev
```

## Benchmarking and Telemetry

GUI sessions automatically save a separate timestamped CSV under `$XDG_STATE_HOME/golnn/history/` (normally `~/.local/state/golnn/history/`). Each file records initial conditions, ecology and control settings every 100 ticks, and the last tick on normal close. These are aggregate measurements. Resuming a brain or replaying each action requires separate checkpoints.

```bash
# Repeatable 1000-agent benchmark using 12 workers
./build/golnn_bench 300 1000 500 100 --samples 3 --seed 42 --workers 12 --brain-tier small

# Compare medium/large brains or the scalar reference kernel
./build/golnn_bench 300 1000 500 100 --brain-tier medium
./build/golnn_bench 300 1000 500 100 --brain-tier large
./build/golnn_bench 300 1000 500 100 --brain-tier small --scalar-brains

# Compare the original fixed regrowth and save ecology telemetry
./build/golnn_bench 3000 300 200 100 --fixed-food --telemetry fixed.csv
./build/golnn_bench 3000 300 200 100 --telemetry adaptive.csv
```

Run a matched-seed experiment (baseline, learning only, thermoregulation only, and combined):

```bash
python3 tools/ab_experiment.py --ticks 3000 --agents 300 --food 200 \
    --workers 12 --seeds 20 --output /tmp/golnn-ab-results.csv

# Requested predator-policy comparison only; each run flushes and can resume
python3 tools/ab_experiment.py --ticks 15000 --seeds 20 --workers 12 \
    --brain-tier small --variants baseline,combined \
    --output experiments/predator-policy/small-baseline-combined-15000.csv
```

All variants use seeds 42 through 61 by default in this example. Means and sample standard
deviations are printed; the CSV retains each individual run for further analysis. Output
directories are created automatically, every completed run is flushed immediately, and
rerunning the same command skips saved variant/seed pairs. These end-of-run measurements
are experiment evidence, not proof of emergent behavior.

`--workers 1` selects the serial fallback; omitting it uses hardware concurrency.
Repeated samples print median timings and verify identical world checksums.

## Building and Running

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd <your-repo-directory>
    ```

2.  **Configure and build with CMake:**
    ```bash
    mkdir build
    cd build
    cmake ..
    make
    ```

3.  **Run the simulation:**
    ```bash
    ./GameOfLifeNN/golnn
    ```

## Renderer Selection

```bash
# Native Vulkan/Wayland (default when available)
./build/GameOfLifeNN/golnn

# Force the existing OpenGL backend
GOLNN_RENDERER=opengl ./build/GameOfLifeNN/golnn

# Start with a larger population
GOLNN_INITIAL_AGENTS=1000 ./build/GameOfLifeNN/golnn
```

Vulkan requires a native Wayland session; other environments fall back to OpenGL.
Shader sources and generated SPIR-V are included. Only developers editing shaders need
`glslang-tools` and `spirv-tools` to run `tools/compile_vulkan_shaders.sh`.

## Controls

*   **`W, A, S, D`**: Move the camera forward, left, backward, and right.
*   **`Left Shift`**: Sprint (moves the camera faster).
*   **`Left Mouse Button + Drag`**: Look around and orient the camera.
*   **`E`**: Spawn 20 new agents into the world.
*   **`R`**: Spawn 100 new food items into the world.
*   **`1`, `2`, `3`**: Select small, medium, or large brains for subsequently spawned agents. Existing agents and their offspring retain their own tier.
*   **`Esc`**: Close the application.
*   **Experiment panel:** Pause/resume the simulation; toggle energy-outcome learning and group thermoregulation; adjust toxic-spawn probability and food lifetime. Changes take effect on the next tick. The panel scrolls vertically, and the window has a minimum size to keep the 3D scene usable.

## Project Structure

*   `GameOfLifeNN/`: The main project directory.
    *   `src/`: Contains the core source code.
        *   `Agent.h/.cpp`: Defines agent behavior, attributes, brains, and the perceive-think-act cycle.
        *   `Simulation.h/.cpp`: Manages the world state, entities (agents, food), and their interactions.
        *   `main.cpp`: The application entry point, responsible for setting up the GTK window and the main simulation/render loop.
        *   `ls3DRNN/`: Implementation of the custom 3D movement RNN.
        *   `lsRNN/`: Implementation of the standard state-selection RNN.
        *   `ls3DGraph/`: The custom GTK OpenGL widget for rendering the 3D scene.
*   `CMakeLists.txt`: The main CMake build script.

