# Predator endurance

Frozen before runs. Compare stock, higher costs alone (0.06 basal and 8x
propulsion), and higher costs with fatigue (10 units of recent work,
0.04 recovery per tick, thrust also fades below 30 adult energy). These
are simulation hypotheses. Keep prey, learning, sensors and attacks unchanged.
Seeds 473653754, 1101 and 1102. Predict greater propulsion spend per visible
predator tick and reduced forward projection per sighting with fatigue.
Report hits per 1000 feeder ticks, attack deaths and populations at 1500.
Sightings are a proxy for pursuit. No manual additions.

Follow-up fixed before new runs. Repeat costs and fatigue on the same
seeds using linear active thrust pricing for both species. Benchmark
--thrust-cost takes priority over the older --swim-cost. Compare visible
propulsion and projection with the corresponding swimming arms. Expect
nonzero effort under obstruction and no propulsion charge for coasting.

## Shared physiology follow-up

Before the comparison, restore 0.03 predator and 0.02 feeder basal costs.
Both have 1 unit of exertion capacity and clear 0.01 per tick (half of a
feeder's full thrust price). Use identical thrust limits and low energy
scaling. Compare 1x and 1.25x predator pricing at 1500 ticks on the same
seeds. Predict less available predator thrust and fewer hits per feeder
tick. No tuning after results.

## Results

Run `bash experiments/endurance/run.sh NEW_DIRECTORY` for the [initial
comparison](results.csv) and `bash experiments/endurance/shared.sh NEW_DIRECTORY`
with a different directory for the [shared follow-up](shared.csv).
Use `python3 experiments/endurance/analyze.py DIRECTORY` for the first
and add `--shared` for the second. Initial swimming jobs used one worker,
thrust follow-ups two. All pairs had matching founders.

The original movement bill was nonzero on every seed, averaging just
0.00249 per predator sighting. Higher costs with predator-only fatigue
reduced approach displacement relative to stock on all seeds, but hit
rates increased on 473653754. The 8x pilot is archived.

With shared endurance, charging predators 25% more reduced hits and attack
deaths on two seeds and increased both on 1102. Mean attack deaths went
from 117 to 100.7. Mean available thrust during sightings declined on two
seeds and rose on 1101. Encounter lengths and actual escapes were not
measured. None of the trials establishes long-term balance.
