#!/bin/bash
#
# Run all 5 backends sequentially. Total runtime ~25-30 min.
# Run from inside the container after sourcing devel/setup.bash.

set -e

WS=/root/subramanian_ws
MODELS_DIR=$WS/src/yolo_benchmark/models
RESULTS_DIR=$WS/src/yolo_benchmark/results

MAX_FRAMES=${MAX_FRAMES:-100}

echo "=== Sweep starting at $(date) ==="
echo "MAX_FRAMES=$MAX_FRAMES"
echo "Results: $RESULTS_DIR"
echo

run_one() {
  local backend=$1
  local label=$2
  echo
  echo "--- [$label] backend=$backend ---"
  roslaunch yolo_benchmark benchmark.launch \
    backend:=$backend \
    run_label:=$label \
    max_frames:=$MAX_FRAMES \
    bag_delay:=20.0
  echo "--- [$label] done ---"
}

# PT (PyTorch) backends — three sizes
run_one "yolov8n.pt" "yolov8n_pt"
run_one "yolov8s.pt" "yolov8s_pt"
run_one "yolov8m.pt" "yolov8m_pt"

# ONNX backends — full paths to nano variants
run_one "$MODELS_DIR/yolov8n_fp32.onnx" "yolov8n_onnx_fp32"
run_one "$MODELS_DIR/yolov8n_int8.onnx" "yolov8n_onnx_int8"

echo
echo "=== Sweep complete at $(date) ==="
ls -la $RESULTS_DIR/