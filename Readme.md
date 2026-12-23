# GameOfLifeNN · golnn

[Sphere contacts for all agents](docs/model.md#agent-contacts) · [Collision pilot](experiments/collisions/README.md)

[Optional inherited response mutations](docs/model.md#optional-mutation-of-inherited-responses) · [Pilot results](experiments/mutation/README.md)

[Launch a configurable voxel tank](docs/voxel-world.md)

[Current handoff](HANDOFF.md) · [Research plan](plan.md)

GameOfLifeNN is a C++23 artificial-life simulation. Blue feeders and yellow predators move through a bounded 3D world, spend energy, find food and pass learned policies to their offspring. The experiment asks which behaviours tiny agents can learn from sensory experience and energy outcomes, and which still depend on teaching.

**Both species survived two teacher-free runs.** Feeders recovered from 31 to 477 on seed 3196691893 and from 31 to 443 on seed 1482433354. Both runs still had predators at close. See the [matched timeline, ancestry and limitations](experiments/recovery/README.md).

After building, run `./tools/voxel_tank.sh` for the shared-endurance tank. Accept the defaults and enter either seed. The launcher suggests seed 42. A bare `./build/GameOfLifeNN/golnn` starts the older environment with supervision enabled.

### Earlier comparisons

In an earlier untouched run with 100 starting agents, 904 feeders remained at tick 10,394. An individual can live for at most 5,000 ticks. The population persisted through turnover, but all predators were gone by tick 4,800.

| What we measured | Result | What it tells us |
|---|---|---|
| [Steering on unfamiliar starting poses](experiments/motor/README.md) | 256 of 256 targets reached with frozen motor weights | Feeders can execute a supplied goal. The teacher still chose the goal. |
| [Stock run, seed 1073256351](experiments/food-learning/stock-1073256351.md) | Toxic contact acceptance fell from 44.7% in the first 1,000 ticks to 25.8% after tick 5,000. Beneficial acceptance reached 83.4% in that last window. | The population discriminated between plants. Personal learning, observation, inheritance and selection all operated together. |
| [Plant profile reversal, seed 42](experiments/food-learning/README.md) | In the last 500 ticks, beneficial acceptance exceeded toxic acceptance by 9.78 percentage points with observation and 6.65 without it. | Both groups still accepted most toxic contacts. One paired run cannot establish a social learning advantage. |

The stock run also showed clustering. To establish flocking we need to measure coordinated movement over time and account for density, food patches and births near parents. [Earlier predator experiments](experiments/predator-policy/README.md) recorded extinction under different mechanics. Their results remain separate.

Both species fund newborns from intake above their adult reserves. To isolate the earlier birth rules use `GOLNN_FEEDER_BIRTH=legacy GOLNN_PREDATOR_BIRTH=legacy` or benchmark flags `--legacy-feeder-birth --legacy-predator-birth`. See the [feeder study](experiments/feeder-birth/README.md). See [energy and reproduction](docs/model.md#reproduction-telemetry) and [intake comparisons](experiments/predator-intake/README.md).

## Build and run

Use `main` and the default Release preset in `build/`. Run commands from the repository root. The core requires a C++23 compiler, CMake 3.28 or newer, pkg-config, GLM and cppcheck. The second package group adds the GUI and optional Vulkan/Wayland path on Debian or Ubuntu.

```sh
sudo apt-get install build-essential cmake pkg-config cppcheck libglm-dev
sudo apt-get install libgtkmm-4.0-dev libsigc++-3.0-dev libglew-dev libgl-dev libvulkan-dev libwayland-dev

cmake --preset default
cmake --build --preset default -j
ctest --test-dir build --output-on-failure
./build/GameOfLifeNN/golnn
```

If the checkout moved, configure with `cmake --fresh --preset default` before rebuilding. CMake skips the GUI when its GTK or OpenGL dependencies are missing. The benchmarks and tests run without a display. OpenAL is optional and unused.

On Wayland, a Vulkan-enabled build tries Vulkan first. Use `GOLNN_RENDERER=opengl ./build/GameOfLifeNN/golnn` for OpenGL. Both renderers read the same immutable snapshots. Checked-in SPIR-V allows normal builds without shader compilers.

## Watch a mixed-brain run

Feeders spend 0.02000, 0.02216 or 0.02488 energy per tick for small, medium or large brains before movement and group savings. Predators spend 0.03000, 0.03216 or 0.03488. In the benchmark, `--equal-basal-cost` restores the 0.02 predator base rate and `--flat-metabolism` disables brain-size upkeep. Use separate result files for each model.

Predators feed on living feeders. Deaths recycle remaining minerals into local organic matter in the voxel tank. No edible carcass is created. Legacy adaptive regrowth targets two beneficial plants per feeder. In the [voxel GUI](docs/voxel-world.md), growth is independent of population. It uses 10,000 nutrient units, a 0.044 growth setting, 2,000 shared food slots and shared thrust and fatigue mechanics. Toxic plants count towards the global food cap only, never the nutrition target. Grouped feeders can save up to 15% of base metabolism. See the [diet comparison](experiments/no-cannibalism/README.md).

The GUI starts with 100 agents and 300 plants in voxel mode (150 in the legacy environment) in a cube 100 units wide. Each starting plant gets a random position within its own equal-volume region. Voxel growth follows local nutrients, light and temperature. The legacy environment uses patch growth. GUI history records this startup setting as `spread_initial_food`. Headless benchmarks retain their historical clustered start. The 90 feeders split into 30 small, 30 medium and 30 large. The 10 predators split 4/3/3, with the extra predator assigned by seed. The right panel tracks all six groups. Only spawns are balanced. Natural births and deaths change the proportions.

The v0.10.1 stock studies above started entirely small-brained. Use `--brain-tier small --one-step-credit` in the benchmark to replay those seeds. For mixed populations, use `--brain-tier mixed`.

At the target 33 ms per tick, one maximum lifespan takes about 2 minutes 45 seconds. Use the tick counter for comparisons.

| Control | Effect |
|---|---|
| W A S D, Shift, left-button drag | Move the camera, accelerate, look around |
| E | Spawn up to 20 agents |
| R | Request 100 plants with a central seed area. Propagation can also extend existing patches. |
| 0 / 1 / 2 / 3 | Select mixed, small, medium or large brains for future manual spawns. Offspring keep the parent’s tier. |
| Right panel | Pause or resume, toggle energy learning or group heat savings, adjust new plant toxicity and food lifetime |
| Esc | Close the window and save the final history sample |

For an untouched observation, leave the population, food and experiment controls unchanged. For a larger initial population use `GOLNN_INITIAL_AGENTS=1000 ./build/GameOfLifeNN/golnn`. The default population cap is 1,000.

Set `GOLNN_TEACHERS=off` to start fully autonomous. Both species then sample movement and learn from energy outcomes. Teacher goals and supervision are disabled, and food learning and observation stay active. Each launch starts a new history with `teachers_enabled` set to 0 or 1. When off, the recorded teaching durations are ignored. Example replay:

```sh
GOLNN_TEACHERS=off GOLNN_SEED=4101106989 ./build/GameOfLifeNN/golnn
```

Teacher-free GUI runs enable two independent responses. `GOLNN_VISUAL_MOTION` controls plant steering for feeders. `GOLNN_OPPONENT_MOTION` controls response to the nearest visible member of the other species for both populations. Each accepts `off`, `explore` (persistent perturbations only) or `learn` (update from energy changes). Set the opponent mode to `off` for the previous plant-only run. Both benchmark flags default to off. For a legacy teacher-free comparison use `./build/golnn_bench 1199 100 150 100 --seed 300 --brain-tier mixed --spread-food --no-teachers --visual-motion learn --opponent-motion learn` including one warm-up tick.

The app normally picks a fresh seed. For reproducible starts set `GOLNN_SEED`, `GOLNN_TEACHER_TICKS` and `GOLNN_RAMP_TICKS` (positive ramp). The default state schedule remains 300/2000. Recent sampled state choices and predator movements now share energy credit with a decay of 0.9 per tick. See the [model](docs/model.md) for the weighting.

**History** is saved automatically under `$XDG_STATE_HOME/golnn/history/`, normally `~/.local/state/golnn/history/`. The timestamped CSV includes the seed, all six population counts, initial state, samples every 100 ticks and a final sample on normal close. The companion [individual history](docs/model.md#individual-histories) tracks each agent and its lineage in a separate `.agents.csv` file. It cannot restore an agent’s brain or reconstruct every intervention.

## How the agents learn

- **State selection.** A recurrent network chooses among eight states. With teachers enabled, new founders start with 300 teacher ticks followed by a 2,000-tick handover. Full state autonomy still allows exploration. Feeder movement continues to receive supervision.
- **Movement.** The motor network learns body-relative translation and rotation. Both species accelerate or brake by up to 0.05 units/tick² with 5% linear drag. They turn at up to 5° per tick with a maximum change of 0.5° per tick² and 10% angular drag each tick. A trainable direct connection complements the hidden layers. Predators receive no pursuit target. Their sampled movements learn from energy changes.
- **Eating.** Feeders see and smell plant characteristics. Within one unit, they taste the specific plant and sample a bite decision. The seed determines which profile is beneficial. Red and green show outcomes to the human viewer.
- **Observation.** A feeder can learn from the last bite of each of up to three nearby visible diners. Witnesses update their own food preferences without receiving the diner’s energy. Their motor network senses the nearest observed meal location and outcome for 30 ticks, plus learned estimates for plants they currently see or smell.
- **Inheritance.** Offspring receive mutated movement and state networks, the parent’s autonomy and its food predictor weights. Each child starts with fresh recurrent memory and no pending credit.

See the [model reference](docs/model.md) for sensor ranges, energy accounting and the exact separation between teacher rules, learned policies and automatic interactions.

## Run headless checks

```sh
./build/golnn_motor
./build/golnn_bench 300 1000 500 100 --samples 3 --seed 42 --workers 12
./build/golnn_bench --help
```

The motor test evaluates supervised steering. The benchmark takes measured ticks, starting agents, starting food and world width. It runs one additional warmup tick. Use the [experiment guide](experiments/README.md) for matched controls, telemetry and interpretation.

## Project map

| Path | Purpose |
|---|---|
| [GameOfLifeNN/src](GameOfLifeNN/src) | Agents, neural networks, ecology, spatial grids, workers, GTK and both renderers |
| [bench](bench) and [test](test) | Headless diagnostics and ten CTest suites |
| [tools](tools) | Matched-seed runner and Vulkan shader compilation |
| [Experiments](experiments/README.md) | Protocols, reports and raw data by model generation |
| [Roadmap](plan.md) | Open questions and proposed measurements |
| [Contributor guide](AGENTS.md) | Build targets, implementation constraints and verification |

### Starting predator share

Use `GOLNN_PREDATOR_SHARE=0.05` for the GUI or `--predator-share 0.05`
in the benchmark. Mixed batches round to the nearest whole animal, giving
95 feeders and 5 predators per 100 agents. Single-tier batches sample
individually. This setting also applies to manually added batches. Offspring
keep the parent species. The default share remains 0.10.

### Bite alerts and incremental learning

Both experiments default to off. Use `GOLNN_BITE_ALERTS=1` or
`GOLNN_INCREMENTAL_OPPONENT=1` to enable either independently. In the
benchmark add `--bite-alerts --incremental-opponent` to match. The
60-tick exploration period remains the same. Both species learn steering
from their own energy. [Experiment details](experiments/bite-alert/README.md).

### Endurance

For the voxel GUI propulsion settings use `--thrust-cost --shared-endurance 1 --predator-movement-multiplier 1.25` in the benchmark. Both species pay in proportion to active thrust. The predator pays 25% more at equal thrust. See [controls](docs/voxel-world.md) and [matched comparisons](experiments/endurance/README.md).
