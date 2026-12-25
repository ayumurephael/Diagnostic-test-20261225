#!/usr/bin/env bash
# Linux. One worker per selected GPU. Start this script once per fresh workspace.
set -euo pipefail
: "${MR_TRACE_CODE:?set MR_TRACE_CODE to the checked-out model repository}"
: "${MR_TRACE_WEIGHTS:?set MR_TRACE_WEIGHTS to the MR-TRACE 19k checkpoint}"
: "${RCA_DATA:?set RCA_DATA to the authorized data and protocol root}"
: "${RCA_REPLAY_DIR:?set RCA_REPLAY_DIR to an external work directory}"
PYTHON="$(command -v "${PYTHON:-python3}")"
HERE="$(cd -- "$(dirname -- "$0")" && pwd -P)"
ROOT="$(dirname "$HERE")"
export MR_TRACE_CODE="$(realpath "$MR_TRACE_CODE")"
export MR_TRACE_WEIGHTS="$(realpath "$MR_TRACE_WEIGHTS")"
export RCA_DATA="$(realpath "$RCA_DATA")"
mkdir -p "$RCA_REPLAY_DIR"
export RCA_REPLAY_DIR="$(realpath "$RCA_REPLAY_DIR")"
export PYTHONPATH="$HERE:$ROOT/src:$ROOT:$MR_TRACE_CODE${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
IFS=, read -r -a devices <<< "${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}"
test "${#devices[@]}" -gt 0
for device in "${devices[@]}"; do
    [[ "$device" =~ ^[0-9]+$ ]] || { echo "GPU_IDS expects e.g. 0,1" >&2; exit 2; }
done
cd "$RCA_REPLAY_DIR"
"$PYTHON" -B "$HERE/params.py"
mkdir -p logs
parallel_stage() {
    local stage=$1 device pid status=0
    local -a pids=()
    for device in "${devices[@]}"; do
        CUDA_VISIBLE_DEVICES="$device" "$PYTHON" -B "$HERE/$stage.py" \
            >>"logs/$stage-$device.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || status=1
    done
    if (( status )); then
        echo "$stage failed. Check $RCA_REPLAY_DIR/logs before resuming." >&2
        return 1
    fi
    echo "$stage complete"
}
parallel_stage probe
parallel_stage mechanism
"$PYTHON" -B "$HERE/archive.py"
CUDA_VISIBLE_DEVICES="${devices[0]}" "$PYTHON" -B "$HERE/verify_depth.py"
parallel_stage stress
parallel_stage calibrate
"$PYTHON" -B "$HERE/bundle.py"
echo "Outputs written to $RCA_REPLAY_DIR"
