#!/bin/bash
set -eu
mkdir "$1"
pids=()
for seed in 473653754 1101 1102; do
    for arm in equal premium; do
        flags=(--thrust-cost --shared-endurance 1)
        if [[ $arm == premium ]]; then flags+=(--predator-movement-multiplier 1.25); fi
        f="$1/$seed-$arm"
        ./build/golnn_bench 1499 100 300 100 --workers 2 "${flags[@]}" --intake-capacity 100 --seed "$seed" --voxels 20 --brain-tier mixed --spread-food --no-teachers --visual-motion learn --opponent-motion learn --swim-cost --max-food 2000 --growth .044 --nutrients 10000 --plant-warmup 750 --telemetry "$f.csv" --agent-log "$f.agents.csv" > "$f.log" &
        pids+=($!)
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
