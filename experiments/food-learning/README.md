# Plant cues and social learning pilot

[Experiment guide](../README.md) · [Stock run with stable profiles](stock-1073256351.md) · [Model reference](../../docs/model.md)

This v5 pilot tested how feeding decisions changed when the two plant profiles swapped nutritional meaning. The [raw social run](social.csv) and [individual-only run](individual.csv) both reproduced byte for byte on v0.10.1.

## Frozen protocol

Before running, fix seed 42, 100 agents, 50 plants, world 100, four workers, small tier, standard ecology and energy learning. Run the benchmark for 1,999 measured ticks plus one warmup. Compare social strength 0.1 with zero. Both runs reverse the two visual and chemical profiles after tick 1,000, including existing plants, keeping energy, toxicity frequency and positions unchanged. No training reset. The separate live GUI uses a fresh seed and stable profiles.

The primary descriptive metric is beneficial acceptance minus toxic acceptance, each measured as bites divided by bites plus refusals for that plant type. Use 500-tick windows, show missing denominators, and count repeated contacts as repeated decisions. Expect preferences to weaken after reversal and recover with experience. Compare the final window between arms. Track witnessed meals and survival. This pilot cannot separate selection from learning or establish a population effect. Preserve negative results and do not retune against this seed.

## Results

| Ticks | With observation, beneficial | With observation, toxic | Difference | Individual only, beneficial | Individual only, toxic | Difference |
|---|---:|---:|---:|---:|---:|---:|
| 1–500 | 184/266 | 64/144 | +24.73 pp | 184/266 | 64/144 | +24.73 pp |
| 501–1,000 | 3/3 | 10/16 | +37.50 pp | 3/3 | 10/16 | +37.50 pp |
| 1,001–1,500 | 12/17 | 21/29 | −1.83 pp | 12/22 | 21/29 | −17.87 pp |
| 1,501–2,000 | 662/836 | 93/134 | +9.78 pp | 665/839 | 167/230 | +6.65 pp |

The final difference between groups was +3.13 percentage points. Both groups still accepted most toxic contacts. The windows surrounding the reversal had few offers, especially the three beneficial contacts just before reversal. Both groups ended with 16 predators. There were 400 feeders and 5,651 witnessed meals with observation, versus 388 feeders without it. Observations count observer–meal pairs. A single seed and a changing population cannot establish an advantage or individual relearning.

## Reproduce

Run from the repository root after building the default Release preset. Use a fresh directory to protect the archived CSVs. The difference column is measured in percentage points (pp).

```sh
out=$(mktemp -d build/reversal.XXXXXX)
./build/golnn_bench 1999 100 50 100 --seed 42 --workers 4 --brain-tier small --reverse-after 1000 --telemetry "$out/social.csv"
./build/golnn_bench 1999 100 50 100 --seed 42 --workers 4 --brain-tier small --reverse-after 1000 --no-observation --telemetry "$out/individual.csv"
```
