#!/bin/bash
set -eu
mkdir "$1"
pids=()
for seed in 3292227156 1101 1102; do
    for share in 10; do
        f="$1/$seed-$share"
        ./build/golnn_bench 1499 100 300 100 --workers 3 --intake-capacity 100 --seed "$seed" --predator-share "0.$share" --voxels 20 --brain-tier mixed --spread-food --no-teachers --visual-motion learn --opponent-motion learn --swim-cost --max-food 2000 --growth .044 --nutrients 10000 --plant-warmup 750 --telemetry "$f.csv" --agent-log "$f.agents.csv" > "$f.log" &
        pids+=($!)
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
