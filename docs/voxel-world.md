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
| Bottom and surface temperatures, −50 to 100 | GOLNN_BOTTOM_TEMP and GOLNN_SURFACE_TEMP | --bottom-temp and --surface-temp | 4 and 24 |
| Surface illumination, 0–1 | GOLNN_LIGHT | --light | 1 |
| Dissolved exchange per face, 0–1/6 | GOLNN_DIFFUSION | --diffusion | 0.08 |
| Organic fraction released, 0–1 | GOLNN_DECOMPOSITION | --decomposition | 0.05 |
| Uptake and germination rate, 0–1 | GOLNN_GROWTH | --growth | 0.044 GUI, 0.04 benchmark |
| Total food slots including meat | GOLNN_MAX_FOOD | --max-food | 2000 GUI, 1000 benchmark |
| Active thrust cost | GOLNN_THRUST_COST | --thrust-cost | 1 GUI, off in benchmark |
| Shared endurance | GOLNN_SHARED_ENDURANCE | --shared-endurance | 1 GUI, 0 benchmark |
| Predator movement multiplier | GOLNN_PREDATOR_MOVEMENT_MULTIPLIER | --predator-movement-multiplier | 1.25 GUI, 1 benchmark |
| Predator basal cost | GOLNN_PREDATOR_BASAL_COST | --predator-basal-cost | 0.03 |
| Older swimming cost, only if thrust cost is off | GOLNN_SWIM_COST | --swim-cost | 1 GUI, off in benchmark |

The launcher prompts for growth, capacity and swimming costs. The default agent cap is 1,000. To restore the prior swimming control, set thrust cost and shared endurance to zero, swimming cost to 1 and predator movement multiplier to 1. Initial and manually added organisms import one unit each. Initial plants use the existing placement policy independently of temperature and light. The benchmark needs `--spread-food` to match the GUI start.

## Environmental clock
The voxel GUI advances only food aging, recycling and local plant growth before tick zero. Animals begin at age zero with unchanged energy and untrained policies. The initial history records the resulting stock, including prehistory in cumulative growth and decay. `initial_plants` counts imported plants. The benchmark defaults to no warmup. To repeat the original GUI start, use `GOLNN_INITIAL_PLANTS=150 GOLNN_PLANT_WARMUP=0`.

Rendering is independent. At 33 ms per simulation tick, intervals 5, 10 and 30 correspond to 165, 330 and 990 ms. Deposits are local, immediate and constant-time. Only scheduled steps traverse the grid for transport, recycling and growth. History sampling and checksums also read the grid. Rates use a 30-tick reference period. Diffusion, uptake and germination probability scale linearly with elapsed ticks. Decomposition compounds. Discrete transport, deposit timing and random draws differ across intervals. Record the interval for comparisons.

## First model

A 100-unit cube with 20 cells per axis has 8,000 five-unit cells. The total dissolved supply starts uniformly distributed. Temperature and light interpolate vertically at cell centres. Light starts at zero at the bottom. Thermal suitability peaks at 22 and falls quadratically to zero at 4 and 40. These are experimental settings. No water currents, oxygen, seasons or new animal senses yet.

Each interior face exchanges dissolved mass once per update. Outer walls are closed. Organic matter mineralizes locally. Empty cells germinate with probability proportional to suitability, light and available nutrients up to one unit. A cell accumulates at most one unit of immature biomass. A full unit becomes a mature plant inside that cell, retaining the ordinary toxicity probability and sensory traits. At the food cap, ready biomass waits. No emergency supply or population target applies. The first version has no immature senescence or seed transport. Fine grids can strand fractional biomass. Resolution changes transport distances and maturation, so compare resolutions separately.

Minerals are separate from calories. Plants and meat transfer minerals on consumption. A predator hit transfers 5% of the prey's current mineral stock. Birth splits stock equally. Every 30 ticks living animals excrete 1% locally. Expired food and both species at death return their remaining stock to local organic matter regardless of food capacity. Decomposition gradually releases dissolved nutrients. No death creates edible meat. These fractions are assumptions for the pilot. Existing caloric predation and reproduction rules remain unchanged.

Sum CSV fields `dissolved`, `organic`, `immature`, `food_minerals` and `agent_minerals` to check material balance, allowing for CSV rounding. `grown` counts successful maturations. Keep manual introductions out of controlled runs. A zero `voxel_side` identifies legacy mode. See [engineering checks](../experiments/voxel-smoke/README.md).
