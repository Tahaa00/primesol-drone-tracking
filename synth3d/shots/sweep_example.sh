#!/bin/sh
# Run from the repository root. Each Blender invocation finishes before the next.
set -eu
for drones in 1 2 4; do
    for rain in 0 0.5 1; do
        python -m synth3d.shot synth3d/shots/sweep_example.yaml \
            --set "drones=$drones" --set "rain=$rain" \
            --out "runs/synth3d/sweep/drones_${drones}_rain_${rain}" "$@"
    done
done
