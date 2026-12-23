# Swimming and plant supply

Protocol fixed before runs. Seeds 1101–1103, 1,000 ticks each, 100 mixed agents,
300 spread plants, 750 plant-only ticks, 20³ cells, teachers off, both sensory
movement learners on, one worker. Hold contacts, mass (one unit each), speed
limits, inheritance and digestion fixed. Compare control (1,000 slots, .040,
flat), growth alone (.044), capacity alone (2,000), both supply changes, swimming
alone and all together. Expect more beneficial bites per feeder tick under both
supply changes and fewer hits per predator tick with swimming. Report each
seed including reversals, sampled stock and terminal populations. No survival
threshold. Growth can change warmup RNG so check founder matching.

Separate plant-only diagnostic before introducing seed dispersal. Predict
the cap binds before mineral exhaustion. Run seed 1101 without animals for
6,000 ticks at .044 and capacities 1,000, 2,000 and 10,000 (above total
minerals). Include a zero-starting-plant control at 10,000. Sample every
100 ticks. Check the sum of mineral pools and peak plants.

## Results

From the repository root run `python3 experiments/swim-food/run.py RAW`,
then `bash experiments/swim-food/plants.sh RAW/plants` and
`python3 experiments/swim-food/analyze.py RAW`. Use a fresh path.
[Paired results](results.csv) use each life's last recorded age as exposure.
Founder records matched. Mean good stock includes the initial sample.
Full samples count exact capacity at 100-tick snapshots, which can miss
temporary saturation between samples.

Supply improved bite rates in all three pairs. Capacity alone was mixed.
Swimming alone made average propulsion cheaper for both species and raised
attack rates in every pair, contrary to prediction. The combined treatment
ended with more of both species on two seeds and more feeders on all three.
These short windows do not establish coexistence.

With no animals both smaller capacities filled. With 10,000 slots the
sampled peak was 3,217 plants and 2,544 remained at tick 6,000. Starting
with zero imported plants yielded 44 after warmup and a peak of 3,204.
Total minerals stayed within 0.01 of the initial inventory at CSV precision.
No parent plant was required. Plant turnover and resource limits operate
even without grazing.

## Nutrient follow-up

Reuse combined controls. Compare 10,000 (+25%) and 12,000 (+50%) with
8,000 at identical settings and seeds. Predict more mature plants produced
after warmup and more beneficial bites per feeder tick. Use the same
1,000-tick horizon. Also compare ungrazed plants at 6,000 ticks under
the 2,000 cap. Keep seeds out of the model.

Both increases raised post-warmup production and beneficial bite rates
on every seed. Mean new plants were 1,994 / 2,132 / 2,181 for 8k / 10k /
12k. Starting counts were identical within seeds. Both higher supplies
reached the ungrazed cap by tick 800 versus 900 at 8k, with identical
6,000-tick cumulative growth of 7,430 versus 7,334. The GUI uses the
smaller increment as a trial. Predator responses varied across seeds.
