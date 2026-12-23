#!/usr/bin/env bash
# Interactive launch only. Each start creates a fresh world and GUI history.
set -eu
cd "$(dirname "$0")/.."
ask() {
	local name=$1 label=$2 default=$3 answer
	read -r -p "$label [$default] " answer
	export "$name=${answer:-$default}"
}
ask GOLNN_VOXELS "Cells per axis (1-64)" 20
ask GOLNN_VOXEL_INTERVAL "Ticks between grid updates (1-30)" 30
ask GOLNN_NUTRIENTS "Total dissolved nutrients" 10000
ask GOLNN_MAX_FOOD "Total food capacity" 2000
ask GOLNN_GROWTH "Plant growth (0-1)" 0.044
ask GOLNN_SWIM_COST "Swimming cost (1 for swimming, 0 for flat)" 1
ask GOLNN_INITIAL_PLANTS "Starting plants" 300
ask GOLNN_PLANT_WARMUP "Plant-only warmup ticks (0-3600)" 750
ask GOLNN_INITIAL_AGENTS "Starting agents (0 for plant-only)" 100
ask GOLNN_INTAKE_CAPACITY "Recent intake capacity (0 disables)" 100
ask GOLNN_PREDATOR_SHARE "Predator share of spawned agents (0-1)" 0.10
ask GOLNN_BOTTOM_TEMP "Bottom temperature" 4
ask GOLNN_SURFACE_TEMP "Surface temperature" 24
ask GOLNN_LIGHT "Surface light (0-1)" 1
ask GOLNN_SEED "World seed" 42
export GOLNN_TEACHERS=off GOLNN_VISUAL_MOTION=learn GOLNN_OPPONENT_MOTION=learn
exec ./build/GameOfLifeNN/golnn
