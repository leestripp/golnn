# Voxel tank

Run `./tools/voxel_tank.sh` from a terminal after building. Press Enter for a default. The launcher disables teachers and enables both learned motion responses. Each launch starts a fresh history. The suggested seed is 42. For the [two recoveries](../experiments/recovery/README.md), enter 3196691893 or 1482433354. For a plant-only world set starting agents to zero. Direct launches without voxel settings retain the original environment and teaching defaults.

| Setting | GUI environment variable | Headless option | Default in launcher |
|---|---|---|---|
| Cells on each axis, 1–64 | GOLNN_VOXELS | --voxels | 20 |
| Simulation ticks per update, 1–30 | GOLNN_VOXEL_INTERVAL | --voxel-interval | 30 |
| Dissolved nutrient mass, 0–1e9 | GOLNN_NUTRIENTS | --nutrients | 10000 GUI, 8000 benchmark |
| Initial mature plants | GOLNN_INITIAL_PLANTS | third positional argument | 300 |
| Plant-only warmup, 0–3600 ticks | GOLNN_PLANT_WARMUP | --plant-warmup | 750 |
| Initial agents | GOLNN_INITIAL_AGENTS | second positional argument | 100 |
| Predator share | GOLNN_PREDATOR_SHARE | --predator-share | 0.10 |
| Recent intake capacity | GOLNN_INTAKE_CAPACITY | --intake-capacity | 100 GUI, 0 benchmark |
| Bite alerts | GOLNN_BITE_ALERTS | --bite-alerts | off |
| Incremental opponent updates | GOLNN_INCREMENTAL_OPPONENT | --incremental-opponent | off |
| Seed | GOLNN_SEED | --seed | 42 in launcher |
| Cool and warm patch endpoints, −50 to 100 | GOLNN_BOTTOM_TEMP and GOLNN_SURFACE_TEMP | --bottom-temp and --surface-temp | 4 and 24 |
| Uniform tank illumination, 0–1 | GOLNN_LIGHT | --light | 1 |
| Dissolved exchange per face, 0–1/6 | GOLNN_DIFFUSION | --diffusion | 0.08 |
| Organic fraction released, 0–1 | GOLNN_DECOMPOSITION | --decomposition | 0.05 |
| Uptake and germination rate, 0–1 | GOLNN_GROWTH | --growth | 0.044 GUI, 0.04 benchmark |
| Population ceiling (0 selects automatic memory protection) | GOLNN_MAX_AGENTS | --max-agents | 0 |
| Food slots (0 selects automatic memory protection) | GOLNN_MAX_FOOD | --max-food | 0 |
| Active thrust cost | GOLNN_THRUST_COST | --thrust-cost | 1 GUI, off in benchmark |
| Shared endurance | GOLNN_SHARED_ENDURANCE | --shared-endurance | 1 GUI, 0 benchmark |
| Predator movement multiplier | GOLNN_PREDATOR_MOVEMENT_MULTIPLIER | --predator-movement-multiplier | 1.25 GUI, 1 benchmark |
| Predator basal cost | GOLNN_PREDATOR_BASAL_COST | --predator-basal-cost | 0.03 |
| Older swimming cost, only if thrust cost is off | GOLNN_SWIM_COST | --swim-cost | 1 GUI, off in benchmark |

The launcher prompts for growth, capacity and swimming costs. To restore the prior swimming control, set thrust cost and shared endurance to zero, swimming cost to 1 and predator movement multiplier to 1. Initial and manually added organisms import one unit each. Initial plants use the existing placement policy independently of temperature and light. The benchmark needs `--spread-food` to match the GUI start.

## Environmental clock
The voxel GUI advances only food aging, recycling and local plant growth before tick zero. Animals begin at age zero with unchanged energy and untrained policies. The initial history records the resulting stock, including prehistory in cumulative growth and decay. `initial_plants` counts imported plants. The benchmark defaults to no warmup. To repeat the original GUI start, use `GOLNN_INITIAL_PLANTS=150 GOLNN_PLANT_WARMUP=0`.

Rendering is independent. At 33 ms per simulation tick, intervals 5, 10 and 30 correspond to 165, 330 and 990 ms. Deposits are local, immediate and constant-time. Only scheduled steps traverse the grid for transport, recycling and growth. History sampling and checksums also read the grid. Rates use a 30-tick reference period. Diffusion, uptake and germination probability scale linearly with elapsed ticks. Decomposition compounds. Discrete transport, deposit timing and random draws differ across intervals. Record the interval for comparisons.

## Plant patches

The 20³ tank starts with 125 randomly weighted nutrient patches, each four cells across. We normalize their weights to preserve the requested mineral supply. The world seed reproduces the map. Diffusion smooths patch boundaries over time.

Reflected light is uniform throughout the cube. Temperature varies across static patches at every depth, with a separate seeded draw and offset from nutrient patches. The older bottom and surface option names now set the two ends of the temperature range. Set both to 22 for uniform peak suitability. At 4 or below, 40 or above, or with light off, plants cannot grow.

On each environmental step, each live plant has a 75% chance to scatter one seed within one world unit. Seeds outside the tank are lost. Each destination cell keeps one randomly selected arrival for that step. A seed multiplies germination probability by four, capped at certainty. Background germination lets plants colonize empty regions. Neither mechanism creates nutrients. A germinating plant stays rooted at the chosen landing point through maturation, even if the parent dies.

Each cell can grow one immature plant at a time. Germination depends on local minerals, light and temperature. Maturation consumes one mineral unit in the destination cell. Mature plants still draw toxicity independently. Ready biomass waits when food slots are full. Spoilage returns minerals at the plant's location. Seed dispersal takes one pass over plants per environmental step and uses fixed scratch space per cell.

The automatic food guard budgets 1/64 of available RAM at 1 KiB per item and, when measured, 1/64 of available VRAM at 256 bytes per item. This is separate from the agent allowance. Missing RAM information falls back to 2,000 slots. Manual additions and natural growth share the recorded `max_food` limit. The older recovery runs used uniform nutrients, vertical light and temperature gradients, no voxel seed dispersal and a 2,000-slot food cap.

Minerals are separate from calories. Plants and meat transfer minerals on consumption. A predator hit transfers 5% of the prey's current mineral stock. Birth splits stock equally. Every 30 ticks living animals excrete 1% locally. Expired food and both species at death return their remaining stock to local organic matter regardless of food capacity. Decomposition gradually releases dissolved nutrients. No death creates edible meat. These fractions are assumptions for the pilot. Existing caloric predation and reproduction rules remain unchanged.

Sum CSV fields `dissolved`, `organic`, `immature`, `food_minerals` and `agent_minerals` to check material balance, allowing for CSV rounding. `grown` counts successful maturations. Keep manual introductions out of controlled runs. A zero `voxel_side` identifies legacy mode. See [engineering checks](../experiments/voxel-smoke/README.md).

## Population safety

The startup estimate protects against runaway memory use. It stays fixed through the run so changes in other apps do not change the simulation rules. It budgets 25% of available RAM at 640 KiB per agent, about twice the measured large-brain footprint. Linux cgroup v2 limits can reduce the budget. Without RAM information the fallback is 1,000 agents.

For a single GPU exposing AMD DRM VRAM counters, rendered runs also budget 25% of remaining VRAM at 1 KiB per agent. Shared GPU memory adds no extra capacity. Headless runs and systems without an unambiguous VRAM reading use RAM alone. The smallest applicable ceiling wins, including any positive manual limit. This estimate cannot guarantee against later memory pressure or slow ticks.

History records the estimate in `memory_ceiling` and the enforced value in `max_agents`. Cumulative `blocked_birth_attempts` counts eligible attempts withheld for lack of room, including retries. `blocked_spawns` counts rejected founders and manual additions. No living agent is removed. For matched trials use the same explicit limit and verify the recorded values.
