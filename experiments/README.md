# Experiment guide

[Simulation guide](../Readme.md) · [Model reference](../docs/model.md) · [Open questions](../plan.md)

## Current teacher-free voxel tank

Start with the [60,000-tick replay](long-run.md) for the current tank. The [two earlier recoveries](recovery/README.md) used different plant placement and ceilings. Keep historical studies separate.

| Study | What it measures |
|---|---|
| [Shared endurance](endurance/README.md) | Equal and 1.25× predator prices, plus the earlier high-cost comparison |
| [Opponent credit](opponent-credit/README.md) | Inherited weights, timing and unfinished updates |
| [Steering windows](escape-window/README.md) | Three shared window lengths and a feeder-only diagnostic |
| [Bite alerts](bite-alert/README.md) | Alerts and incremental learning tested independently and together |
| [Overeating](overeating/README.md) | Costs of recent intake beyond capacity |
| [Starting share](starting-share/README.md) | Two, five and ten predators per 100 founders |
| [Plant supply and swimming](swim-food/README.md) | Growth, nutrients, food capacity and speed-based energy cost |
| [Rejected cooldown](attack-recovery/README.md) | Archived forced delay, removed from the simulation |

## Choose the evidence for the question

| Question | Record | Scope |
|---|---|---|
| How did food supply and predator metabolism affect early counts? | [Nutrition and metabolism](food-metabolism/README.md) | Four matched seeds plus a separate GUI observation. |
| What changed after removing predator cannibalism? | [Predator diet](no-cannibalism/README.md) | Four matched seeds, with neighbour sensing changed too. |
| Does expensive travel limit predator reproduction? | [Predator movement](predator-movement/README.md) | Three paired seeds at 1×, 2× and 4× cost. |
| Does physical separation reduce attacks? | [Sphere contact](collisions/README.md) | Three matched pairs with teacher-free movement. |
| How do surplus births and hit intake affect predator reproduction? | [Predator intake](predator-intake/README.md) | Legacy and four surplus settings, three seeds. |
| How much variation reaches offspring? | [Response mutation](mutation/README.md) | Three profiles across three paired seeds. |
| Do agents approach or avoid visible opponents? | [Opponent motion](opponent-motion/README.md) | Paired full-world motion and attack measurements. |
| Does the learned response transfer to the full ecosystem? | [Full-world pilot](live-motion/README.md) | Teachers off, active neural policies and reproduction. |
| Can a single feeder learn a directional response? | [Sensor and motion experiments](sensor-motion/README.md) | Frozen base policies, energy-trained visual projection, one feeder. |
| Can a trained feeder follow a supplied goal? | [Steering diagnostic](motor/README.md) | Frozen motor weights, unseen poses, supervised goals |
| Can a population persist beyond a founder’s lifespan? | [Stock GUI session](food-learning/stock-1073256351.md) · [CSV](food-learning/stock-1073256351.csv) | One untouched run with stable cues and 10,394 ticks |
| Does seeing other feeders eat change acceptance after cues reverse? | [Reversal pilot](food-learning/README.md) | One matched pair, 2,000 total ticks, changing populations |
| What happened under older mechanics? | [Predator study archive](predator-policy/README.md) | Three continuous-policy protocols, 200 runs in total, all extinct |

The simulation code on tags v0.10.0 and v0.10.1 is identical. The latter marks the release on `main`. The motor study also includes intermediate builds that predate plant recognition. Keep those separate from the v5 rerun. Do not pool the earlier predator matrices with the current runs.

## Compare brain sizes within a population

The GUI now starts mixed. The benchmark and Python runner default to small for compatibility. To record all six starting counts and their trajectories without manual intervention, run from the repository root after building.

```sh
out=$(mktemp -d build/mixed.XXXXXX)
./build/golnn_bench 499 100 50 100 --seed 42 --workers 4 --brain-tier mixed --telemetry "$out/mixed.csv"
```

History and benchmark telemetry include `feeder_small`, `feeder_medium`, `feeder_large`, `predator_small`, `predator_medium` and `predator_large`. The three `brain_*` columns still combine species. Mixed benchmark telemetry includes tick zero. The runner records the selected mode and six final counts. Use a fresh CSV because the schema changed.

Compare each group's growth relative to its recorded founders. A predator tier starting with four has a numerical advantage over one starting with three. Use multiple seeds, or 120 agents for exactly 36 feeders and four predators per tier. Births and deaths can change representation independently of learning ability.

## Reproduce a diagnostic

Build from the repository root using the [default preset](../Readme.md#build-and-run). Use a new output directory for each protocol. These commands write disposable results under `build/`. Copy any results you intend to keep to a named experiment directory with its protocol before cleaning the build.

```sh
out=$(mktemp -d build/diagnostic.XXXXXX)
./build/golnn_motor > "$out/motor.csv"
./build/golnn_bench 1999 100 50 100 --seed 42 --workers 4 --brain-tier small \
    --reverse-after 1000 --telemetry "$out/social.csv"
./build/golnn_bench 1999 100 50 100 --seed 42 --workers 4 --brain-tier small \
    --reverse-after 1000 --no-observation --telemetry "$out/individual.csv"
```

The benchmark adds one warmup tick before timing. A reversal after 1,000 complete ticks first affects tick 1,001. Single-tier benchmark telemetry starts at the first interval and normally samples every 100 ticks. The benchmark accepts `--history-interval 1` for detailed credit audits. This produces much larger logs. Use one sample per telemetry path because each sample opens the file afresh. GUI history adds tick zero, configuration fields and a final row on normal close.

To investigate the stock seed headlessly, use `./build/golnn_bench 10393 100 50 100 --workers 12 --seed 1073256351`. The benchmark prints the final counters even when tick 10,394 falls between telemetry rows. GUI camera movement has no simulation effect. Manually adding food or agents and changing settings create a different experiment.

## Compare policies

```sh
out=$(mktemp -d build/comparison.XXXXXX)
python3 tools/ab_experiment.py --ticks 3000 --agents 100 --food 50 --world 100 \
    --workers 4 --seed-start 42 --seeds 5 --brain-tier small \
    --variants sampled_control,learning_only --output "$out/policy.csv"
```

This is an example comparison. A full study needs a frozen hypothesis, code revision, controls, seeds, duration, metrics, uncertainty method and stopping rules before collecting results. Include failures and extinctions.

| Runner variant | Energy updates | Autonomous policy choice | Group savings |
|---|---|---|---|
| `baseline` | Off | Argmax | Off |
| `sampled_control` | Off | Sampled | Off |
| `learning_only` | On | Sampled | Off |
| `thermoregulation_only` | Off | Argmax | On |
| `combined` | On | Sampled | On |

The default runner includes all except `sampled_control`. Teacher schedules and supervised feeder motion only apply to historical builds. Current variants run autonomously. Turning off energy updates also stops personal and observed food updates. The sampled control keeps state sampling matched. Comparing `baseline` with `combined` changes more than one factor.

The Python runner stores end-of-run summaries. Use `golnn_bench` directly for observation controls, reversals and interval telemetry. The runner resumes by variant and seed and checks the schema and propulsion setting, but it cannot detect every change to the build or protocol. Never reuse a CSV for another configuration. The propulsion cost applies to both species.

## Read a history CSV

For interval counts, subtract the earlier cumulative counter from the later one. Count repeated contacts as separate decisions. Report a missing rate when its denominator is zero.

| Metric | Calculation or interpretation |
|---|---|
| Beneficial bites | `vegetables_eaten - toxic_vegetables_eaten` |
| Beneficial refusals | `declined - toxic_declined` |
| Acceptance of a plant type | Bites of that type divided by its bites plus refusals |
| Toxic share of meals | `toxic_vegetables_eaten / vegetables_eaten`. The GUI and runner use this share. It depends on exposure. |
| Witnessed meals | `witnessed` counts observer–meal pairs. Multiple observers can learn from one diner. |
| Population balance | Starting agents plus births minus deaths, plus any manual spawns |
| Grouping | `grouped_feeder_fraction` measures feeders with another feeder within the group radius. In interval CSVs `grouped_feeders` is a count. The benchmark summary uses that name for the fraction. |
| Autonomy | Population mean of the state handover variable. Feeder motor supervision continues. |
| Predation | `predation_events` counts feeder attacks. Historical runs may also include cannibalism. `meat_eaten` is separate. |
| Predator turning | Lifetime mean in radians per tick in telemetry, degrees per tick in the GUI and benchmark summary |

Population-wide acceptance can change when different individuals survive, reproduce or encounter different plants. Clustering can reflect density or patch placement. A causal learning claim needs controls appropriate to the specific mechanism.
