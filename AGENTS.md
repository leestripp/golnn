<!-- monkeybyte:type: cpp -->

> **Core experiment:** Determine whether agents can learn behavior from sensors and energy preservation—not by programmatically forcing the behavior we want to observe. Hunger and satiation are valid shared sensory/energy features for both predators and prey. Teacher rules are supervision/baselines, never evidence of autonomous learning. Freeze hypotheses and settings before full experiments, and report negative results; never tune rules after seeing outcomes merely to obtain survival, pursuit, feeding, flocking, or another preferred behavior.


# AGENTS.md — GameOfLifeNN

Guidance for AI coding agents working in this repository.

## Project Overview

**GameOfLifeNN** (binary: `golnn`, v0.10.1) is an Artificial Life (A-Life) simulation
written in C++23. Autonomous 3D agents with evolving Recurrent Neural Network (RNN)
"brains" compete for food, reproduce with mutation, and adapt over generations in a
bounded OpenGL-rendered world. The goal is emergent behavior (flocking, pursuit-evasion,
population dynamics) from simple rules plus natural selection.

New agents use standardized small/medium/large tiers from `BrainCatalog.h`; mixed
tier populations are supported and offspring inherit their parent's tier.

Each agent has a **dual-brain architecture**:

- `ls3DRNN` — custom RNN controlling 3D movement/orientation; its hidden state is the
  agent's 4x4 transformation matrix. Teacher-forced on *direction vectors* from sensory
  input (never absolute positions).
- `lsRNN` — standard RNN that selects the high-level behavioral state (`IDLE`, `ROAM`,
  `HUNT`, `FLEE`) from inputs like energy level and distances to food/enemies.

Agent types: **Feeders** (blue, eat vegetation, flee predators) and **Predators**
(yellow, hunt feeders; fallback to meat, then each other). Dead feeders drop `MEAT`
food inside world bounds. Vegetation uses bounded adaptive regrowth by default
(with the original fixed-timer mode available in `SimulationConfig`).

## Tech Stack

| Area      | Technology                                   |
|-----------|----------------------------------------------|
| Language  | C++23 (`CMAKE_CXX_STANDARD 23`, required)    |
| GUI       | gtkmm-4.0 (windowing, event controllers)     |
| Graphics  | OpenGL + GLEW, custom GTK OpenGL widget      |
| Math      | GLM (header-only)                            |
| Signals   | libsigc++-3.0                                |
| Audio     | OpenAL (found by CMake, currently unused in sources) |
| Build     | CMake (min 3.28) + pkg-config                |
| Static analysis | cppcheck (custom `cppcheck` target)      |

## Dependencies (Debian/Ubuntu)

```bash
sudo apt-get install build-essential cmake pkg-config cppcheck \
     libgtkmm-4.0-dev libsigc++-3.0-dev libglew-dev libglm-dev libopenal-dev
```

## Build, Run, Verify

```bash
# Configure & build (CMakePresets.json: default/debug/release/asan/ubsan/tsan)
cmake --preset default
cmake --build --preset default -j
# After moving the checkout, discard absolute-path cache state:
cmake --fresh --preset default

# Headless benchmark — no display needed: ticks agents food world
./build/golnn_bench 300 1000 500 100 --samples 3 --seed 42 --workers 12
# Add --fixed-food for original regrowth, --telemetry run.csv for ecology data

# Smoke test (CTest): constructs a Simulation and ticks it 100x
ctest --test-dir build

# Sanitizer builds run the same test
cmake --preset asan && cmake --build --preset asan && ctest --test-dir build-asan

# Run the GUI simulation (requires a display / GL context)
./build/GameOfLifeNN/golnn

# Static analysis (custom target; CPPCHECK_EXITCODE=2 set on the target)
cmake --build --target cppcheck
```

- Default preset is `Release` (`-O3`); `Debug` adds `-g`; `asan`/`ubsan`/`tsan` enable
  the sanitizers for the core library, bench, and test.
- Verification = warning-clean build (warnings are errors in spirit) + the
  full CTest suite (`smoke` + per-component unit tests) + `golnn_bench` A/B
  for performance work.
- `cppcheck` is a `REQUIRED` find_program at configure time — configure fails without it.

## CMake Targets

- `golnn_core` — static library with the full simulation (`GameOfLifeNN/src/Agent.cpp`,
  `Simulation.cpp`, `SpatialGrid.cpp`, `lsRNN/`, `ls3DRNN/`). No GUI deps; C++23.
- `golnn_bench` — headless benchmark executable (repo-root `bench/bench.cpp`),
  links only `golnn_core`. Run: `./build/golnn_bench <ticks> <agents> <food> <world>`.
- `golnn` — the GTK GUI executable (same sources as before + `main.cpp`, ls3DGraph,
  ls3DNNHelpers, lsStatistics), built only when gtkmm/OpenGL are found
  (`GameOfLifeNN/CMakeLists.txt`). Links: `${GTKMM_LIBRARIES}`, `${SIGC_LIBRARIES}`,
  `GLEW::glew`, `OpenGL::GL`.
- `golnn_smoke_test` — CTest-registered smoke test (repo-root `test/smoke_test.cpp`).
- `golnn_test_spatial_grid`, `golnn_test_lsrnn`, `golnn_test_ls3drnn`,
  `golnn_test_lsvec_tokenizer`, `golnn_test_agent`, `golnn_test_determinism`,
  `golnn_test_thread_pool`, `golnn_test_ecology`, `golnn_test_render_snapshot` —
  unit tests (repo-root `test/`), each a separate
  CTest entry. They use the framework-free harness in `test/test_framework.h`
  (`TEST_CASE`/`CHECK`/`CHECK_NEAR`/`TEST_MAIN`); add new component tests the
  same way and register them with `add_test`.
- `golnn-warnings` — INTERFACE target carrying the extended warning flags, linked
  into `golnn_core`/`golnn_bench` (GUI target pending a warning-clean pass).
- `cppcheck` — custom static-analysis target (root `CMakeLists.txt`).
- Sources are listed explicitly per target (no GLOB) — new files must be added to
  `coreSources` / the GUI target in `GameOfLifeNN/CMakeLists.txt`.

## Project Structure

```
CMakeLists.txt            # Root: deps, flags, cppcheck target, add_subdirectory
GameOfLifeNN/
  CMakeLists.txt          # Defines the golnn executable
  src/
    main.cpp              # Entry point: GTK app/window, main loop, camera controls
    Agent.h / Agent.cpp   # Agent attributes, brains, perceive-think-act cycle
    Simulation.h/.cpp     # World state, spawning, interactions, regrow timer
    SpatialGrid.h/.cpp    # Uniform spatial hash grid for O(k) proximity queries
    bench/bench.cpp       # Headless benchmark: ticks/sec at N agents (repo root)
    test/                 # CTest smoke test + per-component unit tests
    ls3DGraph/            # Custom GTK OpenGL widget (3D scene rendering)
    ls3DRNN/              # Custom movement RNN (transform-matrix hidden state)
    lsRNN/                # State-selection RNN + lsVecTokenizer helper
Readme.md                 # User-facing docs, controls, feature list
icon/                     # App icon
build/                    # Out-of-source build dir (gitignored)
```

Runtime controls: `WASD` camera, `Shift` sprint, mouse-drag look, `E` spawn 20 agents,
`R` spawn 100 food, `1`/`2`/`3` select small/medium/large brains for new agents,
`Esc` quit. Tick rate ~33 ms (`TICK_RATE_MS` in `main.cpp`).

## Code Style & Conventions

- **Indentation: tabs** (existing files mix some spaces — match surrounding code).
- No `.clang-format` / `.editorconfig`; the existing sources are the style reference.
- Member variables use `m_` prefix (`m_energy`, `m_brain`); class names are
  `PascalCase` for framework-level classes and carry an `ls` prefix for the project's
  custom types (`lsRNN`, `ls3DRNN`, `ls3DGraph`, `lsVecTokenizer`).
- **Headers use old-style include guards** (`#ifndef AGENT_H` / `#define` / `#endif`) —
  do not switch to `#pragma once` for consistency.
- Legacy `using namespace std;` appears in headers (`Agent.h`, `lsRNN.h`) and code is
  written accordingly. Match this in existing files; prefer explicit `std::` in **new**
  headers where it doesn't clash with surrounding style.
- Enums are `enum class` with `UPPER_SNAKE` values (`AgentType::FEEDER`, `State::HUNT`).
- Randomness: explicit seeded `std::mt19937` streams from `SimulationConfig` and
  per-agent engines; no shared RNG statics and no `rand()`.
- Runtime limits/settings live in `SimulationConfig` (`max_agents`, `max_food`,
  worker count, regrowth, brain tier); tensor shapes live in `BrainCatalog.h`.
- Warning flags: `-Wall -Wextra` globally. **Keep the build warning-clean**; warnings
  are errors in spirit.
- Comments are plentiful explanatory `//` comments — follow that habit for
  non-obvious simulation logic.

## Conventions & Gotchas for Agents

- Perception layout v5 lives in `Perception.h`: channels 0-30 are legacy-compatible,
  27-34 hold eight states, and 35-49 add motion/goal/context/autonomy. Use named
  indices, not new magic numbers. Vision is
  300 degrees; scent/hearing are omnidirectional. Share spatial-grid visits for
  related senses. `m_sound_events` holds new interaction events and
  `m_audible_sound_events` holds the previous tick for perception; do not clear the
  audible buffer before agents sense it.
- Vegetation propagation: default 75% of spawns spread from an existing plant within
  1 unit; 25% seed new patches. `vegetation_cluster_probability = 0` restores uniform
  spawning. Propagation is transitive (children can leave the founder's radius), and
  meat placement is unchanged. Keep spawning serial and deterministic.
- State autonomy: 300 teacher ticks, then a 2,000-tick handover ramp and 5% bounded
  exploration (`SimulationConfig`). Teacher gradients fade with autonomy. Offspring
  inherit and mutate both brains plus autonomy; do not randomize the state brain on
  reproduction. New states are REST/GRAZE/EXPLORE/INVESTIGATE. Autonomous policy states
  are softmax-sampled when energy learning is enabled. Setting
  `state_autonomy_ramp_ticks = 0` preserves teacher-only behavior for comparison.
- Generic outcome learning: the only learning reward is the next tick's normalized energy
  delta with a running baseline and one-step REINFORCE update. Never add food-type,
  toxicity, friend-count, or flocking rewards. Plant profiles are distinguishable by sight, smell and taste.
  Keep nutritional labels out of perception and teacher targets. FoodPolicy learns
  from measured bite energy deltas, including witnessed outcomes. Red/green is renderer-only. Energy learning
  updates autonomous state policies for all agents and continuous movement policies for
  predators. `energy_reward_learning = false` disables both gradients and restores
  autonomous argmax state selection; predator exploration remains enabled for matched
  baseline/combined mechanics.
- Predator learning has **no supervised pursuit/meat target and no prey-dependent HUNT
  teacher**. `prepare_brain_target()` returns zero movement targets and zero teacher-goal
  perception channels for predators before constructing any feeder target. Do not bypass
  that guard or reintroduce pursuit through another input. Prey/meat direction, distance,
  scent, and hearing are neutral real-world senses and must remain. Predator movement
  samples a seven-value Gaussian policy (translation stddev 0.1, rotation stddev 0.02)
  and applies next-tick energy REINFORCE to the stored action/command/transform. Both
  types anchor raw quaternions to identity (`w += 1`); feeder teacher targets store
  `desired_w - 1`, preserving their intended turn. Merely shrinking zero-centered raw
  quaternion noise does not reduce normalized rotation. Translation magnitude is the
  shared throttle: both types pay `movement_energy_cost_per_unit * accepted_distance`
  after boundary clamping (default 0.02, flat for the entire lifespan, no free-start
  curriculum). Basal metabolism is also shared at 0.02/tick. Predation transfers 5
  energy from prey to predator; meat and vegetation provide 50. Both types expose
  normalized hunger in perception layout v5 (55 movement inputs, 23 state inputs).
  Healthy reserve is 1.5 times reproduction energy; excess food is discarded and
  costs 25% of the excess as generic energy. Hunger never forces a movement/state
  action and there is no feeding/attack timer. The batched supervised movement
  path must exclude predators. Offspring are constructed fresh, so pending action credit
  must not be copied onto a child.
- Group thermoregulation is an environmental metabolic effect, not a behavior rule:
  distance-weighted nearby feeders save at most 15% energy across six full-warmth
  neighbours. ROAM must not steer toward neighbours; friend direction/density are neutral
  senses. Do not claim emergent flocking without multi-seed cohesion measurements.
- Food lifetime defaults to 1,800 ticks for every food type, **including meat**; zero disables spoilage.
  Runtime lifetime changes preserve existing ages. Food age participates in deterministic
  state checksums. Use `tools/ab_experiment.py` for matched-seed baseline/learning/
  thermoregulation/combined comparisons. The runner creates output directories, flushes
  each run, resumes saved variant/seed pairs, and accepts `--variants baseline,combined`.
  Predation and meat-consumption counters are in GUI/benchmark/CSV output. Do not turn
  live measurements into causal claims or mix results across different predator mechanics.
  The first 120-run predator-policy matrix (15k ticks, small/medium/large) ended extinct in
  every run. Reward wiring is integration-tested, but sustained learned hunting is unproven.
  A distinct identity-anchored rotation + flat propulsion-cost follow-up also ended extinct
  in all 40 small-tier runs (baseline vs learning_only). Measured turn is now about 5–7
  degrees/tick, but useful learned hunting remains unproven. The current unified
  low-cost/shared-rotation + 20-energy-predation experiment is a new mechanics generation.
  Do not mix CSV schemas or results across these models.
- The GTK experiment panel stays on the right in a fixed-width vertical scroller. Preserve
  the minimum window size and label wrapping so resizing cannot crush the 3D scene. Runtime
  setters must synchronize with simulation workers and preserve learned policies/food ages.
- Teacher forcing and reproduction/mutation logic are the simulation's core —
  the rules (eating order, detection distances, direction-vs-position teaching,
  population caps) are documented in the code comments and Readme.md; read them
  before modifying that logic.
- Guard population explosions: check `m_config.max_agents` before spawning/reproducing.
  Cleanup compacts agents in place within reserved capacity and reuses offspring
  scratch; do not replace the whole vector each tick. External Agent references are
  still only valid until a compaction/spawn phase changes indexing.
- Any position dropped into the world (e.g. `MEAT` food) must be clamped inside world
  bounds — agents can die outside them.
- The simulation runs on a dedicated `std::jthread` (33 ms fixed timestep, bounded
  catch-up); GTK renders independently. Agent updates also use a persistent thread
  pool (default hardware concurrency), while interactions/reproduction stay serial.
  `worker_count = 1` is the serial fallback. The simulation thread must be joined
  before the Simulation or GTK objects are destroyed.
- Hot-path rules (post-M1/M2, see plan.md): all NN math is `float` in flat
  contiguous arrays; `perceive()`/`train_state_brain()`/NN forward passes reuse
  member scratch buffers (no per-tick heap allocations); `Simulation` rebuilds
  its type-partitioned `SpatialGrid`s and all proximity queries
  go through them (never linear scans of `m_agents`/`m_food`). Perception reads
  other agents from the immutable start-of-tick transform snapshot, never live
  transforms being mutated by workers. GUI reads use atomic immutable
  `WorldSnapshot`s, never direct agent/food access or the world mutex. Headless
  benchmarks set `publish_render_snapshots = false`. If you add a new
  proximity query, add it to the grids — don't reintroduce an O(n) scan.
- `ls3DRNN::forward()` is memoized (movement training is followed by process_step
  with the same input). Any change that mutates weights must invalidate the cache —
  `optimizer_step()` and `mutate()` already do; keep that invariant. Simulation splits
  Agent update into prepare/train/finish phases and calls `train_batch()` only on
  matching catalog tiers; `BrainTier::CUSTOM` always uses the scalar path. Scalar and
  batched execution must remain checksum-equivalent.
- The world boundary is 12 cube edges (24 line vertices), not a central floor grid;
  keep this geometry shared between OpenGL and Vulkan via `m_grid_data`.
- Rendering uses one instanced draw for agents, direct float food buffers, and
  shader-side previous/current transform interpolation. Keep renderer inputs limited
  to `RenderSnapshot.h`; both OpenGL and Vulkan consume this shared boundary.
- Vulkan is the default on Wayland. `GOLNN_RENDERER=opengl` forces the fallback.
  `GOLNN_INITIAL_AGENTS=1000` sets a larger initial population. Never present Vulkan
  directly on GTK's top-level surface (GTK already owns its DRM-sync object); use
  `WaylandSubsurface` for the scene area and let GTK own the controls/input.
  Position the child with `compute_point()` plus `get_surface_transform()` (titlebar
  and native borders), and set its `wp_viewport` destination to the GTK allocation;
  buffer pixels and GTK logical units differ under fractional scaling (e.g. 1.25).
  Use mailbox presentation when available: FIFO/vsync on the GTK thread can block
  pointer-drag processing until mouse release. Camera drags use `Gtk::GestureDrag`;
  frame fence/acquire waits are bounded so rendering cannot stall input indefinitely.
- Vulkan GLSL is in `GameOfLifeNN/shaders`; generated `.spv.inc` arrays are checked in.
  After shader edits run `tools/compile_vulkan_shaders.sh` (requires glslang-tools and
  spirv-tools). Normal builds need no shader compiler. Validation smoke:
  `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation GOLNN_INITIAL_AGENTS=1000 GOLNN_TEST_RESIZE_MS=2000 GOLNN_AUTO_CLOSE_MS=7000 ./build/GameOfLifeNN/golnn`.
- **Wayland + GLEW gotcha**: under Wayland, GTK4's GLArea hands GLEW an EGL
  context, so `glewInit()` returns `GLEW_ERROR_NO_GLX_DISPLAY` (4). GLEW loads
  all *core* GL function pointers before that GLX probe fails, so the error is
  harmless — `ls3DGraph::on_realize()` accepts error 4 but still verifies the
  core entry points (`glCreateShader`/`glGenVertexArrays`/`glBufferData`/
  `glUseProgram`) are non-null before continuing. Don't "fix" this by
  reverting to a hard `!= GLEW_OK` abort, and don't try `GDK_BACKEND=x11` —
  the X11 backend exits silently with no window on this machine.
- `OpenAL` is found by CMake but not linked/used — don't add audio dependencies
  without asking.
- Do not commit anything from `build/`; it is gitignored.
- Ask before adding dependencies or `FetchContent` entries; prefer the standard
  library and existing deps (GLM, sigc++, gtkmm).
