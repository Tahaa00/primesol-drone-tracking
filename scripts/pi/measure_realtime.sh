#!/usr/bin/env bash
# Foreground only. The Pi release launcher accepts just one video argument, so
# use its resolved release, interpreter, HEF, calibration and shared lock directly.
set -euo pipefail
: "${VIDEOS:?Set VIDEOS to the practice root containing clip/video.mp4}"
launcher=${RELEASE:-"$HOME/primesol/run-video"}
release=$(dirname "$(readlink -f "$launcher")")
python="$release/venv/bin/python"
hef="$release/model/drone_run1_576x1024.hef"
config="${CONFIG:-}"
cnn_model="${CNN_MODEL:-}"
cnn_gate="${CNN_TRUST_GATE:-}"
while (($#)); do
    case "$1" in
        --config) config="${2:?Missing --config path}"; shift 2 ;;
        --cnn-model) cnn_model="${2:?Missing --cnn-model path}"; shift 2 ;;
        --cnn-trust-gate)
            if (($# >= 2)) && [[ "$2" != --* ]]; then
                cnn_gate="$2"; shift 2
            else
                cnn_gate="${cnn_gate:-0.85}"; shift
            fi
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [[ -z "$config" ]]; then
    if [[ -n "$cnn_gate" || -n "$cnn_model" ]]; then
        config="$release/configs/realtime_cnn.json"
    else
        config="$release/configs/realtime.json"
    fi
fi
calibration="$release/configs/run1_score_calibration.json"
for file in "$python" "$hef" "$config" "$calibration" \
    "$release/scripts/run_pipeline.py" "$release/scripts/latency_report.py"; do
    [[ -f "$file" ]] || { echo "Missing redeployed file: $file" >&2; exit 2; }
done
# Read the measured choice, rather than silently diverging from the config.
mapfile -t flags < <("$python" - "$config" "$cnn_gate" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
gate_override = sys.argv[2]
keys = {'realtime': '--realtime', 'reentry_motion_bridge': '--motion-bridge',
        'active_velocity_evidence': '--active-velocity-evidence',
        'output_min_support_frames': '--output-min-support-frames',
        'output_min_support_s': '--output-min-support-s',
        'cnn_trust_gate': '--cnn-trust-gate'}
if cfg.get('realtime') is not True or set(cfg) - set(keys):
    raise SystemExit('Expected a realtime config with supported pipeline controls')
if gate_override:
    val = float(gate_override)
    if not 0.0 <= val <= 1.0:
        raise SystemExit('cnn_trust_gate must be in [0, 1]')
    cfg['cnn_trust_gate'] = val
for key, value in cfg.items():
    if value is None:
        continue
    print(keys[key])
    print(('on' if value else 'off') if isinstance(value, bool) else value)
PY
)
((${#flags[@]})) || { echo 'Cannot read realtime config' >&2; exit 2; }
has_gate=0
for flag in "${flags[@]}"; do
    if [[ "$flag" == "--cnn-trust-gate" ]]; then
        has_gate=1
        break
    fi
done
if ((has_gate)); then
    if [[ -z "$cnn_model" ]]; then
        for candidate in "$release/model/f3/model.onnx" "$release/model/cnn_f3.onnx" "$release/model/model.onnx"; do
            if [[ -f "$candidate" ]]; then
                cnn_model="$candidate"
                break
            fi
        done
        cnn_model="${cnn_model:-$release/model/f3/model.onnx}"
    fi
    [[ -f "$cnn_model" ]] || { echo "Missing CNN model: $cnn_model" >&2; exit 2; }
    flags+=(--cnn-model "$cnn_model")
fi
mkdir -p "${OUT_ROOT:-$HOME/primesol/measurements}"
root=$(mktemp -d "${OUT_ROOT:-$HOME/primesol/measurements}/realtime.XXXXXX")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
shopt -s nullglob
videos=("$VIDEOS"/*/video.mp4)
[[ -f "$VIDEOS/video.mp4" ]] && videos+=("$VIDEOS/video.mp4")
((${#videos[@]})) || { echo "No practice video.mp4 files under VIDEOS" >&2; exit 2; }
for mode in inflight2 inflight1 sync inflight4; do
    case "$mode" in
        inflight1) queue=(--hailo-inflight 1) ;;
        inflight2) queue=(--hailo-inflight 2) ;;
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
