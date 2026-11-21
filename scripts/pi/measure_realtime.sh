#!/usr/bin/env bash
# Foreground only. The Pi release launcher accepts just one video argument, so
# use its resolved release, interpreter, HEF, calibration and shared lock directly.
set -euo pipefail
: "${VIDEOS:?Set VIDEOS to the practice root containing clip/video.mp4}"
launcher=${RELEASE:-"$HOME/primesol/run-video"}
release=$(dirname "$(readlink -f "$launcher")")
python="$release/venv/bin/python"
hef="$release/model/drone_run1_576x1024.hef"
config="$release/configs/realtime.json"
calibration="$release/configs/run1_score_calibration.json"
for file in "$python" "$hef" "$config" "$calibration" \
    "$release/scripts/run_pipeline.py" "$release/scripts/latency_report.py"; do
    [[ -f "$file" ]] || { echo "Missing redeployed file: $file" >&2; exit 2; }
done
# Read the measured choice, rather than silently diverging from the config.
mapfile -t flags < <("$python" - "$config" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
keys = {'realtime': '--realtime', 'reentry_motion_bridge': '--motion-bridge',
        'active_velocity_evidence': '--active-velocity-evidence',
        'output_min_support_frames': '--output-min-support-frames',
        'output_min_support_s': '--output-min-support-s'}
if cfg.get('realtime') is not True or set(cfg) - set(keys):
    raise SystemExit('Expected a realtime config with supported pipeline controls')
for key, value in cfg.items():
    print(keys[key])
    print(('on' if value else 'off') if isinstance(value, bool) else value)
PY
)
((${#flags[@]})) || { echo 'Cannot read realtime config' >&2; exit 2; }
mkdir -p "${OUT_ROOT:-$HOME/primesol/measurements}"
root=$(mktemp -d "${OUT_ROOT:-$HOME/primesol/measurements}/realtime.XXXXXX")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
shopt -s nullglob
videos=("$VIDEOS"/*/video.mp4 "$VIDEOS"/video.mp4)
((${#videos[@]})) || { echo "No practice video.mp4 files under VIDEOS" >&2; exit 2; }
for mode in inflight1 sync inflight4; do
    case "$mode" in
        inflight1) queue=(--hailo-inflight 1) ;;
        sync) queue=(--hailo-sync) ;;
        inflight4) queue=(--hailo-inflight 4) ;;
    esac
    results=()
    for video in "${videos[@]}"; do
        name=$(basename "$(dirname "$video")")
        dest="$root/$mode/$name"
        mkdir -p "$dest"
        # A link gives the pipeline its fresh output folder without copying or
        # writing into the original practice folder. Only detection.txt is output.
        ln -s "$(readlink -f "$video")" "$dest/video.mp4"
        flock -w 60 -E 75 /tmp/primesol-pi-benchmark.lock \
            "$python" -B "$release/scripts/run_pipeline.py" \
            --source "$dest/video.mp4" --hef "$hef" \
            --hef-score-calibration "$calibration" --decoder opencv \
            --camera-correction off "${flags[@]}" "${queue[@]}"
        [[ -f "$dest/detection.txt" && ! -f "$dest/detection.txt.json" ]]
        results+=("$dest/detection.txt")
    done
    echo "$mode — $root"
    "$python" -B "$release/scripts/latency_report.py" "${results[@]}"
done
printf 'Results: %s\n' "$root"
