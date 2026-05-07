#!/usr/bin/env python3
"""
benchmark_detector_node.py

Subscribes to a KITTI camera topic and runs YOLO inference with a configurable
backend. Logs per-frame latency, detection count, and confidence statistics to
a CSV. Publishes annotated images for visual confirmation.

Author: Subramanian
Course: ROS Term Project, Part 2
"""

import csv
import os
import time
import resource
from pathlib import Path

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String

from ultralytics import YOLO


class BenchmarkDetectorNode:
    def __init__(self):
        rospy.init_node("benchmark_detector", anonymous=False)

        # --- params ---
        self.backend = rospy.get_param("~backend", "yolov8n.pt")
        self.input_topic = rospy.get_param("~input_topic", "/kitti/camera_color_left/image_raw")
        self.result_image_topic = rospy.get_param("~result_image_topic", "/benchmark/image")
        self.results_dir = rospy.get_param("~results_dir", "/root/subramanian_ws/src/yolo_benchmark/results")
        self.run_label = rospy.get_param("~run_label", self.backend.replace(".", "_").replace("/", "_"))
        self.conf_thres = rospy.get_param("~conf_thres", 0.25)
        self.warmup_frames = rospy.get_param("~warmup_frames", 5)
        self.max_frames = rospy.get_param("~max_frames", 0)  # 0 = unlimited

        rospy.loginfo("[benchmark] backend=%s input=%s label=%s",
                      self.backend, self.input_topic, self.run_label)

        # --- model ---
        # Ultralytics auto-detects .pt vs .onnx based on extension.
        self.model = YOLO(self.backend, task="detect")
        rospy.loginfo("[benchmark] model loaded")

        # --- io ---
        self.bridge = CvBridge()
        self.pub = rospy.Publisher(self.result_image_topic, Image, queue_size=1)
        self.sub = rospy.Subscriber(self.input_topic, Image, self.image_cb, queue_size=1, buff_size=2**24)

        # --- logging ---
        Path(self.results_dir).mkdir(parents=True, exist_ok=True)
        self.csv_path = os.path.join(self.results_dir, f"{self.run_label}.csv")
        self.csv_file = open(self.csv_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "frame_idx", "stamp_sec", "backend", "latency_ms",
            "num_detections", "mean_conf", "peak_rss_mb"
        ])

        self.frame_idx = 0
        self.processed = 0
        rospy.loginfo("[benchmark] writing to %s", self.csv_path)
        rospy.on_shutdown(self.shutdown)

    def image_cb(self, msg: Image):
        if self.max_frames and self.processed >= self.max_frames:
            if not getattr(self, "_done_logged", False):
                rospy.loginfo("[benchmark] reached max_frames=%d, shutting down", self.max_frames)
                self._done_logged = True
                rospy.signal_shutdown("max_frames reached")
            return

        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logwarn("[benchmark] cv_bridge failed: %s", e)
            return

        # Inference
        t0 = time.perf_counter()
        results = self.model.predict(
            img, conf=self.conf_thres, verbose=False, device="cpu"
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Skip warmup frames in the CSV (first inferences include lazy init)
        self.frame_idx += 1
        if self.frame_idx <= self.warmup_frames:
            return

        # Stats
        result = results[0]
        boxes = result.boxes
        num_det = int(boxes.shape[0]) if boxes is not None else 0
        if num_det > 0:
            mean_conf = float(boxes.conf.cpu().numpy().mean())
        else:
            mean_conf = 0.0

        peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # On Linux, ru_maxrss is in KB
        peak_rss_mb = peak_rss_kb / 1024.0

        self.csv_writer.writerow([
            self.frame_idx,
            f"{msg.header.stamp.to_sec():.6f}",
            self.backend,
            f"{latency_ms:.3f}",
            num_det,
            f"{mean_conf:.4f}",
            f"{peak_rss_mb:.1f}",
        ])
        self.processed += 1

        # Publish annotated image
        annotated = result.plot()
        try:
            out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            out_msg.header = msg.header
            self.pub.publish(out_msg)
        except Exception as e:
            rospy.logwarn("[benchmark] publish failed: %s", e)

        if self.processed % 50 == 0:
            rospy.loginfo("[benchmark] %d frames processed, last latency=%.1fms",
                          self.processed, latency_ms)

    def shutdown(self):
        try:
            self.csv_file.flush()
            self.csv_file.close()
        except Exception:
            pass
        rospy.loginfo("[benchmark] CSV closed: %s (%d rows)",
                      self.csv_path, self.processed)


if __name__ == "__main__":
    try:
        BenchmarkDetectorNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass