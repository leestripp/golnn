# Sensors as Attention Layers — Research Survey

The [original research question](../prompt.txt) asked whether attention can combine sensor readings. This survey dates from 2026-11-28. The [current model](model.md) still uses fixed vectors. The [long replay](../experiments/long-run.md) used the same sensor layout and did not test attention. The [shared-endurance observations](../experiments/recovery/README.md) use these fixed vectors. An attention experiment remains on the [research plan](../plan.md).

A sensor token can represent one modality or one observed entity. Self-attention lets tokens exchange information. Cross-attention lets a smaller set of learned queries collect information from them. The references below motivate a design to test. They do not establish a benefit in this simulation.

## Direct precedents (papers + code)

### Architecture-level: sensor data -> attention layers

- **Perceiver / Perceiver IO (DeepMind, 2021)** — arXiv:2103.03206, 2107.14795. The
  canonical answer to "can arbitrary sensor data be injected into attention": learned
  latent queries cross-attend to raw inputs (images, audio, point clouds,
  proprioception). Fixed-size latent bottleneck regardless of input size.
  Code: github.com/google-deepmind/perceiver.
- **HPT — Heterogeneous Pre-trained Transformers (Wang et al., MIT, NeurIPS 2024
  Spotlight)** — arXiv:2409.20537, liruiw.github.io/hpt. Closest match to our idea for
  *control*: each sensor modality (proprioception, vision, language) gets a small learned
  tokenizer that maps it into tokens in a shared embedding space; one shared transformer
  trunk processes the tokens for many different robot embodiments. Attention maps show
  dense attention between proprioception and vision tokens.
- **Flamingo (DeepMind, 2022)** — Perceiver Resampler + *gated cross-attention* injects
  visual tokens into a frozen language model. The "inject sensor tokens into an existing
  network via cross-attention" pattern, at LLM scale.
- **Gato (DeepMind, 2022)** — tokenizes ALL modalities (text, images, button presses,
  proprioception) into one sequence for a generalist transformer agent. Proof that
  proprioceptive sensor streams work as plain tokens.
- **Octo (2024)** and **OpenVLA (2024)** — open-source generalist robot policies:
  tokenized observations + transformer trunk -> actions. GitHub: octo-models/octo,
  openvla/openvla.

### RL policies attending over entities/observations (most relevant to our world)

- **Relational Deep RL (Zambaldi et al., DeepMind, 2018)** — arXiv:1806.01830.
  Self-attention over *entity observations* (objects in the scene) feeding a model-free
  policy; learned relational reasoning, interpretable attention maps, better
  generalization than flat-vector baselines. Directly analogous to treating each
  perceived food/predator as a token.
- **Attentional Policies for Cross-Context Multi-Agent RL (Tacchetti et al., 2019)** —
  arXiv:1905.13428. Attention over a *variable number* of other agents — solves the
  "variable K nearest neighbours" problem that flat fixed-size perception vectors can't
  express.
- **Learning Vision-Guided Quadrupedal Locomotion (RSS 2021)** — stacked transformer
  encoder self-attends over proprioceptive + visual feature tokens for real locomotion
  control.
- **VIMA (ICML 2022)** — robot manipulation from multimodal (language + image) token
  prompts.
- **Decision Transformer (2021)** — trajectory as tokens (returns/states/actions);
  a possible reference for studying temporal context beyond the current one-step update.

### Attention *selecting* sensors (active perception)

- Attentive sensor selection: RL learns which virtual sensors to attend to for the task
  at hand.
- "Optimal Sensor Placement Based on Attention Mechanism ... with Deep RL" (2025) —
  attention weights guide where sensors should be.
- **TokenLearner (Google, 2021)** — learned module selects which spatial tokens are worth
  computing on (adaptive sensor budget).
- Active-perception RL drones reorient cameras to reduce uncertainty (attention over
  where to look, not just what to process).

### Sensor fusion in applied domains

- TransFuser and multi-modal policy fusion for end-to-end autonomous driving — attention
  fuses camera/LiDAR streams into a driving policy.
- Cross-modal attention fusion for deformable-object grasping RL (arXiv:2504.15595).
- Multi-source field-sensor fusion with cross-modal attention + RL (agritech).
- Multivariate time-series transformers routinely treat sensor channels as tokens (HAR,
  CNC anomaly detection).

## Relevance to v0.10.1

The v5 movement network takes 55 command channels plus a flattened pose and includes a learned direct path to seven outputs. The state RNN takes 23 inputs. The feeder's taste predictor separately learns from personal bites and observable neighbour outcomes. A 30-tick trace distributes observational updates. There is no attention layer in any of these paths.

The strongest reason to test attention is loss of information when many entities are nearby. The closest visible plant and strongest smell can come from different plants. A feeder can also see several neighbours that are compressed into direction and density summaries. Entity tokens could preserve which observations belong together.

The [steering diagnostic](../experiments/motor/README.md) already reached all held-out targets with supplied goals. A more informative test would use distractors, conflicting cues and unfamiliar layouts. [Stock-run clustering](../experiments/food-learning/stock-1073256351.md) alone cannot establish whether one neighbour influenced a decision.

## Candidate experiment

1. Freeze the question, training budget, seeds, entity limit and held-out worlds. Measure the current CPU time, memory and parameter count on the same hardware.
2. Gather a bounded set of visible entities through existing spatial grids. Preserve body-relative directions, normalized distances, plant profiles and visibility rules. Never send nutritional labels or hidden teacher decisions to the policy.
3. Compare a flat network and an attention network given the same observations. Include the existing nearest-entity representation as a separate reference so extra information and architecture can be distinguished.
4. Try a small cross-attention block with two to four learned queries. Keep the action representation, teacher exposure, exploration, ecology and credit horizon fixed.
5. Measure held-out performance, cost per tick, allocations and reproducibility across scalar and parallel paths. Use controlled removal of observations to investigate reliance on particular cues. Attention weights alone cannot establish causation.

Treat memory, delayed credit and experience pooling as separate experiments. A better sensory representation can still leave the policy unable to associate an early action with a later energy change.

Sources: arXiv 2103.03206, 2107.14795, 2409.20537, 1806.01830, 1905.13428, 1712.06567,
2504.15595; liruiw.github.io/hpt; github.com/google-deepmind/perceiver;
octo-models/octo; openvla/openvla; RSS 2021 VLRR.
