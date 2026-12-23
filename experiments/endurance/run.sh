#!/bin/bash
set -eu
mkdir "$1"
pids=()
for seed in 473653754 1101 1102; do
    for arm in control costs fatigue thrust combined; do
        flags=()
        if [[ $arm != control ]]; then flags+=(--predator-basal-cost .06 --predator-movement-multiplier 8); fi
        if [[ $arm == thrust || $arm == combined ]]; then flags+=(--thrust-cost); fi
        if [[ $arm == fatigue || $arm == combined ]]; then flags+=(--predator-endurance 10); fi
        f="$1/$seed-$arm"
        ./build/golnn_bench 1499 100 300 100 --workers 1 "${flags[@]}" --intake-capacity 100 --seed "$seed" --voxels 20 --brain-tier mixed --spread-food --no-teachers --visual-motion learn --opponent-motion learn --swim-cost --max-food 2000 --growth .044 --nutrients 10000 --plant-warmup 750 --telemetry "$f.csv" --agent-log "$f.agents.csv" > "$f.log" &
        pids+=($!)
    done
done
for pid in "${pids[@]}"; do wait "$pid"; done
