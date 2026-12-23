# Immediate credit and bite alerts

Before running, compare stock, incremental opponent updates alone, alerts
alone and both. Seeds 3123418581, 1101 and 1102, 1500 ticks, teachers off,
60 ticks per exploration draw, current tank settings. Expect fewer hits
per 1000 feeder ticks and more outward feeder projection with both than
stock. Check alert exposure, predator projection and deaths on every seed.
Keep both switches independent. No artificial rewards or escape targets.

Run `bash experiments/bite-alert/run.sh NEW_DIRECTORY` then
`python3 experiments/bite-alert/analyze.py NEW_DIRECTORY` from the repository
root. [Per-seed results](results.csv) include cumulative sight-line movement
per sighting, with negative values indicating outward displacement. Alert
counts include victims hearing their own calls and all lives, including deaths.
Every shared population history field matched the earlier 60/60 controls.

Mean hits per 1,000 feeder ticks were 7.74 control, 7.83 incremental,
6.03 alerts and 9.56 combined. Both together increased hit rates, attack
deaths and predator pursuit displacement in every pair. Feeder movement
was more outward in only one combined pair. The prediction failed. Alerts
alone reduced hit rates in two pairs and increased them in one. These
results do not establish learned alarm recognition or sustained survival.
