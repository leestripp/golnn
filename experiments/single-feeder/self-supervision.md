# Predicting movement from experience

## Protocol fixed before running

Repeat the [single-feeder protocol](README.md) with the same 16 seed/distance pairs and exploration streams. Test whether predicting actual local translation improves held-out plant contact over energy-only training. Secondary measures are mean closest distance and root mean squared vector prediction error per step. Check the raw sampled translation as a reference predictor because in free space it already specifies the displacement unless speed is capped.

Add a zero-initialized three-output linear predictor using the last hidden motor activations and the three sampled translation components scaled by 5. After each action use actual displacement expressed in the previous body frame as the target. Use half squared error, normalized online gradient descent for the predictor (0.05 divided by one plus squared input norm), and accumulate its hidden gradient at unit weight into the ordinary motor batch. Treat sampled commands as fixed inputs. Keep energy credit, motor outputs, environment and noise unchanged. No food coordinates, distance or reward enter the prediction target. Freeze both updates in evaluation. This is a benchmark-only test.

## Results

| Start | Phase | Reached | Ate | Mean closest distance | Prediction RMSE (units/tick) |
|---|---|---:|---:|---:|---:|
| 3 | Before | 11/128 | 11 | 2.1332 | 0.17327 |
| 3 | Training | 16/320 | 15 | 2.3174 | 0.01469 |
| 3 | After | 0/128 | 0 | 2.5065 | 0.000072 |
| 10 | Before | 0/128 | 0 | 8.6740 | 0.17314 |
| 10 | Training | 0/320 | 0 | 8.8078 | 0.01450 |
| 10 | After | 0/128 | 0 | 8.7087 | 0.000081 |

The [trial records](self-supervised.csv) contain sums of squared vector errors. Divide each phase total by total ticks and take the square root. All pre-training probes matched the energy-only baseline. No seed improved its post-training contact count over that baseline at either distance. Both models ended with zero contacts.

Using the sampled command itself as the displacement prediction gave RMSE below 0.000001 units/tick in every phase. Unobstructed local translation already closely matches the action. Predicting this mapping leaves little reason to learn anything about the plant. This test only shares hidden features. It does not plan over candidate actions or predict future energy.

Reproduce from the repository root with:

```sh
cmake --build build --target golnn_single_feeder
./build/golnn_single_feeder --self-supervised > build/self-supervised.csv
cmp build/self-supervised.csv experiments/single-feeder/self-supervised.csv
```
