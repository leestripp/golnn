# Same policy, two profiles

## Protocol fixed before running

Test whether the simpler signed projection can discriminate two visible plant profiles in one policy. Use new seeds 100–115, each with its ordinary and reversed profile assignment (swap at tick 1). Both assignments share all exploration streams and initial weights. Use the first test's settings except as follows.

Train the same policy for 80 attempts, 40 of each outcome shuffled together. Each attempt has one plant at distance 3 straight ahead. The first tick is unmodified. Read the feeder's actual two visual trait channels at that tick. For the rest of the attempt use a gain equal to the dot product of two learned weights with those traits. Compare a single shared gain with no trait input. Both use the first pilot's weight perturbation and energy update independently per weight, with one shared return baseline per policy. The command only contributes while the object is visible. The policy has no access to plant labels or assignment. As before, base network and contact acceptance are frozen.

Evaluate without weight perturbation or learning, at distance 10 only. Use 16 fresh directions per seed distributed over the visible field (uniform azimuth and forward cosine in [-0.8, 1]). Each direction and exploration stream is used with both outcomes, both modes and both profile assignments. The primary score is beneficial contact rate minus harmful contact rate. Report both separately, including failures, energy and the number of seeds with positive separation for both profile assignments. The two assignments and repeated trials are paired checks, not independent seeds. No simultaneous choice or live ecosystem is tested.

## Results

| Mode | Appearance assignment | Beneficial contacts / 256 | Harmful contacts / 256 | Difference |
|---|---|---:|---:|---:|
| Shared | Original | 240 | 240 | 0 pp |
| Shared | Reversed | 240 | 240 | 0 pp |
| Trait weights | Original | 256 | 48 | 81.25 pp |
| Trait weights | Reversed | 256 | 48 | 81.25 pp |

Every contact led to consumption within the test window. With trait weights 13 of 16 seeds separated the two outcomes under both assignments. Seeds 103, 104 and 113 approached both in every probe. The shared controller failed to reach either profile in seed 106 and reached both in all other seeds. Reversing the assignment here means retraining from scratch. The test does not establish adaptation to a midlife change.

[Summary by seed](mixed-summary.csv) · [Trials](mixed.csv) · [Reproduction](README.md#reproduction)
