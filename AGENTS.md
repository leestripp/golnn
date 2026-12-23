<!-- monkeybyte:type: cpp -->

# AGENTS.md — GameOfLifeNN

Work on `main`. Use `build/` for routine development, tests and benchmarks. See [the current handoff](HANDOFF.md) for the current baseline and next experiments.

**Core experiment.** Test what agents learn from sensors and energy preservation. Hunger and satiation are shared physiological inputs. Keep teacher supervision separate from evidence of autonomous learning. Freeze hypotheses and settings before full experiments, retain negative findings and never tune rules after seeing outcomes merely to obtain survival, pursuit, feeding or flocking.

## Start here

- [User guide](Readme.md) covers installation, controls and history. [Model reference](docs/model.md) documents the tick, neural inputs, energy and interactions.
- [Experiment guide](experiments/README.md) distinguishes telemetry, controls and archived model generations. [Research plan](plan.md) tracks outstanding work.
- The [long replay](experiments/long-run.md) used seed 512652399 and automatic memory guards. Keep media and run exports outside Git. The earlier [voxel recovery runs](experiments/recovery/README.md) used teachers off, 60-tick responses, shared endurance 1 and a 1.25× predator propulsion multiplier. Use `./tools/voxel_tank.sh` for this setup.
- The historical stock run on seed 1073256351 ended with 904 feeders at tick 10,394. Predators were gone by tick 4,800. Clustering and population-level food discrimination require controlled follow-up.

## Architecture

The GUI defaults to balanced mixed batches. Headless defaults retain the small-tier seeded path. Use `--brain-tier mixed` to compare size groups. Keep tier selection separate from inheritance and track both species in snapshots and CSVs.

The C++23 core runs independently of GTK. Each agent owns an eight-state recurrent policy and a movement network with a 4×4 transform as hidden state. Feeders also use a two-weight bite predictor. Offspring inherit the parent's tier, mutated neural policies, autonomy and food weights. Clear hidden decision memory, gradients and pending credit. Synchronize the newborn's pose, previous pose and movement state after clamping.

Teacher paths are commented out. In historical builds with teachers enabled, feeder movement receives supervision throughout life. Predator movement learns from sampled action outcomes. The state teacher supplies ROAM only to predators. Predators attack nearby feeders before eating meat. They cannot attack other predators. Deaths in voxel worlds return minerals to local organic matter. No deaths spawn meat. Non-voxel worlds default to bounded adaptive regrowth.

## Build and verification

Use CMake 3.28+, a C++23 compiler, pkg-config, GLM and cppcheck. The GUI needs gtkmm-4.0, sigc++-3.0, GLEW and OpenGL. Vulkan and Wayland client support are conditional. See [installation packages](Readme.md#build-and-run).

```sh
cmake --preset default
cmake --build --preset default -j
ctest --test-dir build --output-on-failure
./build/golnn_motor
./build/golnn_bench 300 1000 500 100 --samples 3 --seed 42 --workers 12
./build/GameOfLifeNN/golnn
cmake --build build --target cppcheck
```

- The default preset is Release. After moving a checkout use `cmake --fresh --preset default`, then rebuild. cppcheck is required at configuration time.
- Verify a warning-clean build and all ten CTest suites. Compare matched headless benchmark runs for performance changes.
- Use separate presets only when needed. AddressSanitizer (`asan`), ThreadSanitizer (`tsan`) and UndefinedBehaviorSanitizer (`ubsan`) create disposable debug builds. For example, `cmake --preset asan && cmake --build --preset asan && ctest --preset asan`. These builds are unsuitable for timing comparisons.
- `golnn_core` contains the simulation. `golnn_bench` runs headless worlds. `golnn_motor` measures supervised navigation on unseen poses. `golnn` is the GUI. The warning interface is `golnn-warnings`.
- The smoke target is `golnn_smoke`. The nine `golnn_test_*` targets cover the spatial grid, both RNNs, tokenizer, agents, determinism, thread pool, ecology and render snapshots. Use `test/test_framework.h` and register new suites in the root CMake file.
- Source lists are explicit. Update `GameOfLifeNN/CMakeLists.txt` for core and GUI sources. Root-level `bench/`, `test/`, `tools/`, `experiments/` and `docs/` are siblings of `GameOfLifeNN/`.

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

- Perception v6 lives in `Perception.h`. Channels 27–34 hold eight states, 35–49
  hold motion, goals and context, 50 holds hunger, and 51–54 hold two visual and
  two odour channels. Channels 55–60 hold meal offset, outcome and learned plant estimates. Use named indices. The 23 state inputs end in four plant
  channels. Vision spans 300 degrees. Default opponent, food, scent and sound
  ranges are 15, 25, 12 and 20 units. Feeder friend vision reaches 10 units.
  Scent and hearing are omnidirectional. Share spatial-grid visits for
  related senses. `m_sound_events` holds new interaction events and
  `m_audible_sound_events` holds the previous tick for perception; do not clear the
  audible buffer before agents sense it.
- Legacy vegetation propagation: default 75% of spawns spread from an existing plant within
  1 unit; 25% seed new patches. `vegetation_cluster_probability = 0` restores uniform
  spawning. Propagation is transitive (children can leave the founder's radius), and
  Voxel growth uses local light, temperature and nutrients. Keep spawning serial and deterministic.
- Historical state autonomy: 300 teacher ticks, then a 2,000-tick handover ramp and 5% bounded
  exploration (`SimulationConfig`). Teacher gradients fade with autonomy. Offspring
  inherit and mutate both brains plus autonomy; do not randomize the state brain on
  reproduction. New states are REST/GRAZE/EXPLORE/INVESTIGATE. Autonomous policy states
  are softmax-sampled when energy learning is enabled. Setting
  `state_autonomy_ramp_ticks = 0` preserves teacher-only behavior for comparison.
- Advance the state RNN once per tick and train on the sampled transition.
  Credit the last action before applying a batch. State and predator movement
  rewards use the next normalized energy delta with a running baseline. Exclude
  the transfer to offspring. Never add food-type, toxicity, friend-count or
  flocking bonuses. Energy learning off disables state and motor reward gradients
  and food updates. State choices default to argmax in this mode unless
  `sample_frozen_policy` is enabled. Teacher training and predator exploration remain.
- Plant profiles vary by seed. Keep nutritional labels out of sensors and
  teacher targets. The renderer alone uses red and green for outcomes.
  Feeders sample a bite on contact. `FoodPolicy.h` learns from actual bite energy.
  After feeding and before predation, select up to three nearest eligible diners
  through the feeder grid. Each observer must see the diner and plant and smell
  the plant. Use the last bite per diner, the observer's odour and the measured
  outcome. Apply 10% strength over 30 ticks by default. Never pay the observer
  or copy the diner's private actions. Keep meal indices valid until observation ends.
- Preserve the world-space perception buffer. Use `movement_input()` for scalar
  and batched training, execution and policy replay. Body-relative targets and
  directions, normalized distances and pose scaling must agree across paths.
  The learned linear path starts at zero. Include it in mutation, optimizer
  updates, gradient clearing, copying and checksums.
- Predator learning has **no supervised pursuit/meat target and no prey-dependent HUNT
  teacher**. `prepare_brain_target()` returns zero movement targets and zero teacher-goal
  perception channels for predators before constructing any feeder target. Do not bypass
  that guard or reintroduce pursuit through another input. Prey/meat direction, distance,
  scent, and hearing are neutral real-world senses and must remain. Predator movement
  samples a seven-value Gaussian policy (translation stddev 0.1, rotation stddev 0.02)
  and adds the stored action/command/transform gradient to a decaying eligibility trace. Both autonomous policies use normalized 0.9 decay. Clear traces at birth and when learning is toggled. Both
  types anchor raw quaternions to identity (`w += 1`); feeder teacher targets store
  `desired_w - 1`, preserving their intended turn. Merely shrinking zero-centered raw
  quaternion noise does not reduce normalized rotation. Translation magnitude is the
  shared throttle. Voxel GUI runs charge active thrust before obstruction, with
  shared fatigue and a predator multiplier. Preserve accepted-distance and
  swimming controls. Legacy adaptive regrowth targets two beneficial plants per feeder. Body metabolism is 0.02/tick for feeders and 0.03 for predators, plus 0.00002 per catalog hidden neuron above 108. Group savings apply only to body metabolism. Predation transfers 5
  energy from prey to predator. Meat and beneficial plants supply 50 before reserve limits. Toxic plants cost 25. Both types expose
  normalized hunger in perception layout v6 (61 movement inputs, 23 state inputs).
  Healthy reserve is 1.5 times reproduction energy. Surplus funds offspring.
  Recent intake overload and remaining excess each cost 25% on their respective discarded amounts. Hunger never forces a movement/state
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
  Prefer `sampled_control,learning_only` to match policy sampling. Use the
  benchmark directly for `--no-observation` and `--reverse-after`. Use a new
  output path when mechanics or settings change. The [predator archive](experiments/predator-policy/README.md)
  preserves three earlier negative studies. Keep them separate from v5 data.
- GUI history uses the XDG state directory under `golnn/history/`. Start before
  launching the simulation thread and finish after joining it. Preserve the
  initial sample, 100-tick intervals and last partial interval. A history CSV
  cannot restore the world. Never overwrite archived experiment files.
- The GTK experiment panel stays on the right in a fixed-width vertical scroller. Preserve
  the minimum window size and label wrapping so resizing cannot crush the 3D scene. Runtime
  setters must synchronize with simulation workers and preserve learned policies/food ages.
- Teacher forcing and reproduction/mutation logic are the simulation's core —
  the rules (eating order, detection distances, direction-vs-position teaching,
  population caps) are documented in the code comments and docs/model.md; read them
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
- CMake probes for optional OpenAL without linking it — don't add audio dependencies
  without asking.
- Do not commit anything from `build/`; it is gitignored.
- Ask before adding dependencies or `FetchContent` entries; prefer the standard
  library and existing deps (GLM, sigc++, gtkmm).
