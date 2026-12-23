# Opponent credit audit

Initial review of the three 60/60 controls in the escape-window pilot
suggested inherited weights and different sighting rates. Replay the same
worlds at one-tick logging resolution to separate within-life changes,
birth weights and selection. Check the observed weights against completed
60-action windows. Classify by whether hits and plant meals occurred.
Count hits in unfinished windows at death and cutoff separately. Test
whether most feeder hits fall in windows that never finish and whether
most positive predator change happens in hit windows. These are
descriptive associations on the same seeds, not independent replication.

## Reproduction and findings

From the repository root use `bash experiments/opponent-credit/run.sh NEW_DIRECTORY`
and `python3 experiments/opponent-credit/analyze.py NEW_DIRECTORY ESCAPE_WINDOW_DIRECTORY`.
The second input is the raw output of the escape-window runner. Every
100-tick sample matched including population and energy telemetry. The
new history interval changes recording frequency only. All windows start
on a sighting and close before the next action after 60 ticks. Analysis
checks that observed steering weight changes occur only at those boundaries.

Across [three seeds to tick 1500](results.csv), 5,602 of 9,434 received
hits were in unfinished feeder windows at death. A further 482 were
pending at cutoff. Predators completed windows containing 8,409 hits and
had 1,025 pending. This measures eligibility for the separate steering
update. State and motor networks also learn on individual ticks.
Mean signed weight change per completed window containing a hit was
−0.047 for feeders (380 windows) and +0.030 for predators (659).
These windows may include meals, baseline changes and other costs.

1,777 of 1,810 feeder births preceded the parent's first recorded hit
or the parent never took one. All 220 predator births followed or coincided
with a hit. Successful avoidance can also produce a hit-free life.
Birth means include zero-initialized founders among survivors. Under
baseline response mutation children copy the opponent weight exactly.
These results describe the timing of inheritance, not a causal estimate
of what would happen without inheritance.
