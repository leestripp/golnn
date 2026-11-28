# Sensors as Attention Layers — Research Survey

Research request (prompt.txt, 2026-11-28): "Is it possible to inject sensor data in as
attention layer data? Has anyone tried this — white papers, GitHub/GitLab?"

**Short answer: Yes — extensively.** The idea is an established pattern in robot learning
and embodied AI. The standard formulation is "sensor tokens": each sensor
channel/modality/observed entity is encoded as a token, and attention (self- or
cross-attention) fuses them instead of concatenating everything into one flat input
vector. Nobody appears to have tried it specifically in *evolved artificial-life agents
with tiny per-individual brains* — that niche is open.

Lee's call (2026-11-28): this is worth trying with our own design. This document is the
reference for that future experiment; see the linked section in plan.md.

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
  attention handles temporal credit assignment — relevant to plan.md's hypothesis #1
  (one-step credit assignment too local).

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

## Relevance to GameOfLifeNN (lsRNN / ls3DRNN)

Current design: 51-value flat perception vector -> small MLP (movement, hidden state =
4x4 transform) + 19-value vector -> one-layer RNN (state). Perception layout v4: vision
(300 deg), scent, hearing, hunger, energy trend, velocity, boundary/threat proximity.

What attention would buy (per the literature):

1. **Variable entity counts** — each visible food/predator/neighbour as its own token
   (type embedding + relative direction/distance) instead of "nearest-K" compression.
   Solves the "one closest object hides the local crowd" limitation noted in plan.md M5.
2. **Relational inductive bias** — attention over entities generalizes better than flat
   MLP (Zambaldi et al.).
3. **Interpretability** — attention maps show which sensed entity drives the action;
   useful for the project's "measure, don't claim" ethos.
4. **Modality routing** — cross-attention can weight vision vs scent vs hearing per
   context (attentive sensor selection).

What it does NOT fix (important, matches plan.md's ranked hypotheses):

- **Credit assignment.** Attention is a *representation* upgrade, not a
  learning-algorithm upgrade. The successful sensor-token papers all pair attention with
  replay buffers, shared species policies, target critics, and large decorrelated batches
  (exactly hypotheses 1-2). Swapping the MLP for attention while keeping one-step
  on-policy REINFORCE would likely still fail.
- **Compute budget.** Per-agent per-tick attention is far costlier than a 96-neuron MLP;
  1,000 agents at ~4 ms/tick on CPU would not survive a naive swap. The literature's
  successes are either big-batch off-policy training or small populations (3 predators /
  10 prey).
- **Parameter count.** Smallest sensible attention block >> 5,007 params; plan.md says
  capacity is unproven as the bottleneck, so this adds cost before the bottleneck is
  confirmed.

## Suggested minimal experiment (our own design, to be scheduled)

Per Lee's direction this is worth trying with our own architecture. Sketch, to be
pre-registered before running (per the Rules for Every Milestone):

- Perceiver-style micro-block: entity tokens (each perceived food/predator + self-state
  token), 1-2 self-attention layers or 1 cross-attention layer with 2-4 learned latents,
  output -> existing 7-value Gaussian policy head. Everything else frozen.
- Compare MLP vs attention under identical sensors, energy rules, and seeds. Sequence it
  after (or alongside) the credit-assignment/experience-pooling work, since those are the
  known blockers — an attention front-end on one-step REINFORCE is expected to fail for
  the same reasons the MLP does.
- Neuroevolution variant: attention policies are evolvable (Deep Neuroevolution,
  arXiv:1712.06567), but at much higher sample cost.
- Watch the per-tick cost: benchmark any attention block against the 4.06 ms/tick
  1,000-agent budget before scaling the population.

## Bottom line

"Sensors as attention data" is proven, mainstream, and well-tooled (Perceiver, HPT,
Gato, Octo, relational RL). The novel/unexplored part is doing it with **tiny
per-individual evolved brains inside a continuous ALife ecosystem**. The project's own
research notes identify credit assignment and experience fragmentation, not
representation, as the likely learning blockers — so attention is a real experiment
worth running, but it should be paired with (not substituted for) the
learning-algorithm fixes.

Sources: arXiv 2103.03206, 2107.14795, 2409.20537, 1806.01830, 1905.13428, 1712.06567,
2504.15595; liruiw.github.io/hpt; github.com/google-deepmind/perceiver;
octo-models/octo; openvla/openvla; RSS 2021 VLRR.
