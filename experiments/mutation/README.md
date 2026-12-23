# Inherited response mutation pilot

Frozen before running on the voxel and life-history working tree based on v0.11.0.
Compare baseline (exact response copies), standard (2% per new weight, uniform
±0.01), and broad (10%, ±0.05). Both RNNs retain 2% ±0.01 in every arm.
Eligible responses are one opponent weight per animal and four additional
plant weights per feeder. No changed learning, energy or attack mechanics.

Three paired fresh seeds 601–603, 1,200 ticks including warmup, one worker,
100 mixed agents, 150 spread plants, width 100, voxel side 20, default mineral
and climate settings, teachers off, visual and opponent learning on.
Expect broad > standard > baseline in mean absolute parent-child change per
eligible response weight in each seed. Count actual changes after clipping.
Secondary descriptive measures are predator travel per visible tick, hits,
beneficial and toxic meals, and both living counts. Show all seeds and paired
ranges. No significance or survival claim. Reject mismatched starts, missing
samples, mismatched birth totals, impossible changes or nonzero baseline changes.

## Results

[Per-world summary](summary.csv). Each row below averages three worlds at
tick 1,200. Changed fractions pool actual changes over eligible weights.

| Profile | Changed | Mean absolute change | Feeders | Predators | Hits | Travel per sighting | Beneficial meals | Toxic meals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0/2601 | 0 | 135.3 | 148.7 | 1454.7 | 0.08661 | 224.3 | 52.0 |
| Standard | 59/2979 | 0.000102 | 162.0 | 148.0 | 1415.3 | 0.08388 | 262.0 | 60.7 |
| Broad | 300/2992 | 0.002512 | 154.7 | 155.7 | 1523.3 | 0.08457 | 254.3 | 64.0 |

The predicted ordering held in all three seeds. Relative to baseline,
standard increased mean absolute weight change by 0.000089–0.000108 and
broad by 0.002182–0.002798. Standard feeder differences were +71, +7
and +2 in seed order. Broad differences were +83, −35 and +10. Standard
reduced hits by 31–47 while broad changed them by −157 to +411. Both
arms increased mean toxic meal counts. Meal totals depend on population.
These short runs do not establish better learning, balance or survival.
Both species and several responses were varied together. Keep baseline
as default and confirm with fresh seeds before choosing a profile.

Run from the repository root with a new output directory.

```sh
python3 experiments/mutation/run.py NEW_DIRECTORY
python3 experiments/mutation/analyze.py NEW_DIRECTORY
```

The birth log stores signed opponent change, summed absolute plant change
and actual changed weight count. Count each birth once. The same values
persist on subsequent samples. Exploration noise and credit traces start
fresh. No new random draw advances either parent's or child's policy stream.
