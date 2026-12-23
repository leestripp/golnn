#!/bin/bash
set -eu
mkdir "$1"
for pair in 1000-300 2000-300 10000-300 10000-0; do
    ./build/golnn_bench 5999 0 "${pair#*-}" 100 --workers 1 --seed 1101 --voxels 20 --plant-warmup 750 --spread-food --no-teachers --growth .044 --max-food "${pair%-*}" --telemetry "$1/$pair.csv" > "$1/$pair.log"
done
for n in 10000 12000; do
    ./build/golnn_bench 5999 0 300 100 --workers 1 --seed 1101 --voxels 20 --plant-warmup 750 --spread-food --no-teachers --growth .044 --max-food 2000 --nutrients "$n" --telemetry "$1/n$n.csv" > "$1/n$n.log"
done
