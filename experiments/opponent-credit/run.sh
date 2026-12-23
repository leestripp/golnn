#!/bin/bash
set -eu
mkdir "$1"
pids=()
for seed in 3123418581 1101 1102; do
    f="$1/$seed"
    ./build/golnn_bench 1499 100 300 100 --workers 3 --history-interval 1 --intake-capacity 100 --seed "$seed" --voxels 20 --brain-tier mixed --spread-food --no-teachers --visual-motion learn --opponent-motion learn --swim-cost --max-food 2000 --growth .044 --nutrients 10000 --plant-warmup 750 --telemetry "$f.csv" --agent-log "$f.agents.csv" > "$f.log" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
