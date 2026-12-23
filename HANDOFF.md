# GoLNN handoff · v0.12.0 · 23 December 2026

**Paused for feedback.** The 60,000-tick experiment and film are complete. Leave the model unchanged while Lee reviews the results and gathers feedback. No further runs are scheduled.

[Run guide](Readme.md) · [Voxel controls](docs/voxel-world.md) · [Model](docs/model.md) · [Experiments](experiments/README.md) · [Plan](plan.md)

## Where we stopped

The [long replay](experiments/long-run.md) ended with 514 feeders and 714 predators. Population ranges narrowed in each third. The combined population passed the old 1,000-agent limit without reaching the automatic memory guard. Neither survival nor convergence across other seeds is established.

The current tank uses uniform light, warm and cold patches, local plant dispersal, nutrient recycling and shared endurance. Teacher paths remain commented out. The [earlier recoveries](experiments/recovery/README.md) used different plant placement and limits. Keep those observations and manually disturbed runs separate.

## When work resumes

1. Review feedback before choosing a new experiment. Build on main with `cmake --preset default && cmake --build --preset default -j6` and run `ctest --test-dir build --output-on-failure`.
2. For a visual replay use `./tools/voxel_tank.sh` with seed 512652399 and the defaults. Histories cannot restore learned states.
3. For confirmation, preselect unseen seeds, an endpoint and the recovery test. Record every tick for exact ranges. Retain failures and report memory guard interventions. Test changes to learning or metabolism separately.

## Film

The final export is `life-in-a-cube-extended.mp4`. The separate results cut is `cube-long-results.mp4`. Keep production files, footage, narration and raw logs outside Git. The original narration level played correctly in an external player. The quiet MonkeyByte playback remains a separate issue.
