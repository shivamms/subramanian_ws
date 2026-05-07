# subramanian_ws — ROS Term Project

**Course:** CS 7075 — Artificial Intelligence & Robotics  
**Student:** Subramanian Mayakkaruppan  
**KSU ID:** 001191511  
**Instructor:** Soomok Lee  
**Submission Date:** May 8, 2026  

---

## Overview

This workspace contains the ROS Noetic term project submission for CS 7075. It includes two parts:

- **Part 1** — HDL Localization: 3D LiDAR-based localization using NDT scan matching on the Zenodo HDL bag dataset
- **Part 2** — YOLOv8 + LiDAR Perception Benchmark: a custom ROS package (`yolo_benchmark`) that extends `ultralytics_ros` with multi-backend inference benchmarking on the KITTI autonomous driving dataset

---

## Repository Structure

```
subramanian_ws/
├── Dockerfile                        # Reproducible ROS Noetic build environment
├── run.sh                            # Docker run command
├── README.md                         # This file
└── src/
    └── yolo_benchmark/               # Student-built ROS package (Part 2)
        ├── CMakeLists.txt
        ├── package.xml
        ├── README.md
        ├── scripts/
        │   ├── benchmark_detector_node.py   # Multi-backend YOLO benchmark node
        │   ├── pipeline_status_node.py      # Live pipeline telemetry overlay
        │   ├── export_onnx.py               # ONNX export + INT8 quantization
        │   ├── run_sweep.sh                 # Multi-backend sweep runner
        │   └── analyze_results.py           # Aggregation + chart generation
        ├── launch/
        │   └── benchmark.launch             # Configurable benchmark launcher
        ├── results/
        │   ├── yolov8n_pt.csv               # YOLOv8n PyTorch results
        │   ├── yolov8s_pt.csv               # YOLOv8s PyTorch results
        │   ├── yolov8m_pt.csv               # YOLOv8m PyTorch results
        │   ├── yolov8n_onnx_fp32.csv        # YOLOv8n ONNX FP32 results
        │   ├── benchmark_summary.csv        # Aggregated comparison table
        │   └── benchmark_results.png        # Latency + size tradeoff chart
        └── models/
            ├── yolov8n_fp32.onnx            # Exported ONNX FP32 model
            └── yolov8n_int8.onnx            # Dynamically quantized INT8 model
```

---

## Part 1 — HDL Localization

### Description

`hdl_localization` is a 3D LiDAR-based localization package by Koide et al. It uses Normal Distributions Transform (NDT) scan matching to align live LiDAR scans against a prebuilt point cloud map, tracking the vehicle's 6-DOF pose in real time.

### Dependencies

```bash
# ROS packages
sudo apt-get install -y \
  ros-noetic-pcl-ros \
  ros-noetic-geodesy \
  ros-noetic-nmea-msgs \
  ros-noetic-libg2o

# Source packages (clone into src/)
git clone https://github.com/koide3/hdl_localization.git
git clone https://github.com/koide3/ndt_omp.git
git clone https://github.com/SMRT-AIST/fast_gicp.git --recursive
git clone https://github.com/koide3/hdl_global_localization.git
```

### Bag File

Download from Zenodo:

```bash
mkdir -p bags && cd bags
wget https://zenodo.org/records/6960371/files/hdl_400.bag.tar.gz
tar -xzf hdl_400.bag.tar.gz
rm hdl_400.bag.tar.gz
```

### Build and Run

```bash
# Build
cd subramanian_ws
catkin build
source devel/setup.bash

# Terminal 1 — launch localization
roslaunch hdl_localization hdl_localization.launch

# Terminal 2 — launch RViz
export DISPLAY=:1
LIBGL_ALWAYS_SOFTWARE=1 rviz -d src/hdl_localization/rviz/hdl_localization.rviz

# Terminal 3 — play the bag
rosbag play bags/hdl_400.bag --clock
```

Set an initial pose estimate using the **2D Pose Estimate** button in RViz to start NDT scan matching.

---

## Part 2 — YOLOv8 + LiDAR Perception Benchmark

### Description

This part extends [`ultralytics_ros`](https://github.com/Alpaca-zip/ultralytics_ros) — an open-source ROS package integrating YOLOv8 detection with LiDAR point cloud fusion on the KITTI dataset — with a custom benchmark package `yolo_benchmark`.

### Motivation

Object detection latency directly affects safety margins in autonomous vehicle systems. The `yolo_benchmark` package quantifies inference performance across multiple YOLOv8 backends (PyTorch, ONNX FP32, ONNX INT8) to identify the optimal deployment configuration for CPU-based ROS perception pipelines.

### Dependencies

```bash
# Clone upstream package
git clone -b noetic-devel https://github.com/Alpaca-zip/ultralytics_ros.git

# Install ROS deps
sudo apt-get install -y \
  ros-noetic-vision-msgs \
  ros-noetic-image-view \
  ros-noetic-pcl-ros

# Install Python deps
pip3 install ultralytics torch torchvision opencv-python-headless onnx onnxruntime matplotlib pandas
```

### KITTI Bag

The bag ships with the `ultralytics_ros` repo via Git LFS:

```bash
cd src/ultralytics_ros
git lfs pull
ls -lh rosbag/kitti_2011_09_26_drive_0106_synced.bag
# Should be ~1.26 GB
```

### Build

```bash
cd subramanian_ws
catkin build yolo_benchmark
source devel/setup.bash
```

### Run — Baseline Pipeline

```bash
# Terminal 1 — upstream tracker + RViz
roslaunch ultralytics_ros kitti_tracker_with_cloud.launch yolo_model:=yolov8n.pt

# Terminal 2 — bag player
cd src/ultralytics_ros/rosbag
rosbag play kitti_2011_09_26_drive_0106_synced.bag --clock --loop --rate 0.5
```

### Run — Benchmark Node

```bash
# Single backend benchmark (runs max_frames then exits cleanly)
roslaunch yolo_benchmark benchmark.launch \
  backend:=yolov8n.pt \
  run_label:=yolov8n_pt \
  max_frames:=100 \
  bag_delay:=20.0

# Results written to: src/yolo_benchmark/results/yolov8n_pt.csv
```

### Run — Full Sweep (all backends)

```bash
# Export ONNX models first
python3 src/yolo_benchmark/scripts/export_onnx.py

# Run all backends sequentially (~25 min under x86 emulation)
./src/yolo_benchmark/scripts/run_sweep.sh
```

### Run — Pipeline Status Overlay

```bash
# Publishes live telemetry as RViz text marker on /pipeline_status
python3 src/yolo_benchmark/scripts/pipeline_status_node.py
```

Add a **Marker** display in RViz subscribing to `/pipeline_status` to see live FPS and sync diagnostics.

### Analyze Results

```bash
python3 src/yolo_benchmark/scripts/analyze_results.py
# Prints comparison table + saves benchmark_results.png
```

---

## Benchmark Results

Evaluated on KITTI `2011_09_26_drive_0106_synced.bag`, 100 frames each after 5-frame warmup. Platform: x86 emulation (Apple Silicon Mac, Docker, CPU-only inference).

| Backend | Median Latency | Mean Detections | Model Size |
|---|---|---|---|
| YOLOv8n (PyTorch) | 1436 ms | 10.8 | 6.25 MB |
| YOLOv8s (PyTorch) | 2175 ms | 13.2 | 21.50 MB |
| YOLOv8m (PyTorch) | 3956 ms | 12.4 | 52.00 MB |
| YOLOv8n (ONNX FP32) | **971 ms** | 11.4 | 12.26 MB |
| YOLOv8n (ONNX INT8)* | N/A | N/A | 3.34 MB |

**Key findings:**
- ONNX FP32 is **1.48× faster** than PyTorch on identical YOLOv8n weights
- YOLOv8s offers the best detection-count-per-millisecond ratio
- INT8 quantization achieves **3.67× size compression** (12.26 → 3.34 MB)
- INT8 inference blocked by `ConvInteger` op in ONNX Runtime 1.16.3 on x86 emulation — documented as engineering finding

![Benchmark Results](src/yolo_benchmark/results/benchmark_results.png)

---

## Docker Setup

A reproducible build environment is provided via Docker:

```bash
# Build the image (one-time, ~8 minutes)
docker build --platform linux/amd64 -t subramanian_ws:latest .

# Run the container
./run.sh
```

The container uses `osrf/ros:noetic-desktop-full` as the base image with all ROS and Python dependencies pre-installed.

---

## Platform Notes

| Component | Version |
|---|---|
| ROS | Noetic Ninjemys |
| OS | Ubuntu 20.04 (x86 emulation via Rosetta) |
| Python | 3.8.10 |
| PyTorch | 2.4.1+cu121 (CPU-only) |
| ONNX Runtime | 1.16.3 |
| Ultralytics | 8.4.46 |

---

## References

- [hdl_localization](https://github.com/koide3/hdl_localization) — Koide et al.
- [ultralytics_ros](https://github.com/Alpaca-zip/ultralytics_ros) — Alpaca-zip
- [KITTI Dataset](http://www.cvlibs.net/datasets/kitti/) — Geiger et al.
- [Zenodo HDL bag](https://zenodo.org/records/6960371) — Koide et al.
