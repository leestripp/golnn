# Can a feeder learn which way to respond to a visible object?

## Protocol fixed before running

Hypothesis: sustained exploration of a small set of motor weights makes delayed energy feedback easier to use. Compare a learned sensor-change model with an equally persistent symmetric direct projection, unrestricted matrix learning and a frozen control. Check for the opposite response when intake costs energy. No changes to GUI defaults.

One small feeder, one stationary object. Use fresh independent policies per plant outcome and seed (42–49). Keep ordinary physics, random initial neural weights, plant profiles, motor exploration and stochastic state and bite choices. Freeze existing networks and taste learning in all arms to isolate the new motor update. A new world starts each attempt with energy 100 and identity pose. No teachers, births, spoilage, neighbours or regrowth. Stop at consumption or 300 ticks. No distance, contact or steering reward. Record all runs.

Train for 40 attempts, plant 3 units ahead. Evaluate frozen before and after on 16 identical held-out exploration streams per seed at each of 3 and 10 units. Use new bearings equally spaced in azimuth at 60 degrees from forward, covering both horizontal and vertical changes. Primary outcome is contact within 300 ticks at 10 units for beneficial plants. Also report 3-unit contact, consumption, per-seed results, final energy and harmful-plant outcomes. Repeated attempts within seeds are dependent.

- Frozen control retains the original zero direct weights.
- Matrix learns all nine weights between local visual bearing and local translation independently.
- Tied learns a single signed coefficient multiplying the identity matrix. This supplies axis correspondence but no preferred sign.
- Predictive learns a 3×3 linear map from sampled local translations to the change in perceived relative position. Compare successive visible observations in a common frame using measured rotation. Start from zero, use normalized least mean squares with step 0.25 and denominator 0.01 plus squared action norm. Hold the projection fixed each attempt, using the transpose of the previous learned map scaled by a signed coefficient. Losing visibility skips the prediction update. No world target positions enter the learner.

All trainable arms start at zero. Add independent Gaussian weight perturbations once per training attempt (SD 0.2, divided by sqrt(3) per matrix entry for comparable expected squared translation). No weight perturbations during evaluation. Update each parameter by 0.1 times its standard normal draw times the centered return. Bound parameters to ±1. The return is the sum of per-step energy changes divided by 50, each clipped to ±1. Running baseline starts at zero with decay 0.9. This is a different time scale of energy credit from the stock per-tick algorithm. Results test the full experimental setup, not prediction in isolation.

## Results

The [per-seed summary](summary.csv) and [trial data](trials.csv) show the following contact counts after training. Each column has 128 attempts across eight seeds.

| Mode | Beneficial 3 | Beneficial 10 | Harmful 3 | Harmful 10 |
|---|---:|---:|---:|---:|
| Frozen | 13 | 0 | 11 | 0 |
| Matrix | 112 | 112 | 0 | 0 |
| Tied | 128 | 128 | 0 | 0 |
| Predictive | 128 | 128 | 0 | 0 |

The matrix failed on seed 44 at both distances. Prediction and tied weights reached the same contact ceiling. This test cannot establish a benefit of self-supervision over providing axis correspondence. Each plant outcome had its own policy here. Follow-ups tested [both appearances in one policy](mixed.md) and [continuous learning without resets](lifetime.md).

The experiment supplies a direct path for a visual direction to affect translation. The tied architecture constrains that response to a signed multiple of the bearing. The sign and magnitude are learned. This is a strong architectural assumption. No target action, proximity reward or food label is supplied. Results apply to this experimental controller with frozen base networks.

## Reproduction

Run from the repository root. The lifetime mode sends per-seed records to stderr and frozen probes to stdout. The summarizer checks and reads the archived CSVs.

```sh
cmake --preset default
cmake --build build --target golnn_sensor_motion
./build/golnn_sensor_motion > build/trials.csv
./build/golnn_sensor_motion --mixed > build/mixed.csv
./build/golnn_sensor_motion --lifetime > build/probes.csv 2> build/lifetime.csv
for f in trials mixed probes lifetime; do cmp "build/$f.csv" "experiments/sensor-motion/$f.csv"; done
python3 experiments/sensor-motion/summarize.py
```
