# Recent intake and overeating

Before running, compare disabled vs 100 units of recent intake capacity
(two standard meals), clearing one unit per tick. Excess positive intake
is wasted and costs 25% of the excess immediately. No changes to attack
eligibility, age, reproduction, supervision or grant of energy below capacity.
Use starting-share 10% controls through tick 1500 on seeds 3292227156,
1101 and 1102. Predict both species incur penalties, with a higher cost
per predator tick. Report births and both populations even if costs do
not reduce predator growth. This is an early comparison only.

Run `bash experiments/overeating/run.sh NEW_DIRECTORY`, then
`python3 experiments/overeating/analyze.py STARTING_SHARE_DIRECTORY NEW_DIRECTORY`.
[Results](results.csv) use each life's last age through tick 1500.
Both species incurred costs. Mean penalties per 1,000 agent ticks were
2.43 for feeders and 32.06 for predators. Predator counts fell in every
pair and feeder counts rose. This does not establish long-term balance.
Controls used one worker, trials three. Founder positions and tiers matched.
