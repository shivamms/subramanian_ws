#!/usr/bin/env python3
"""
pipeline_status_node.py

Publishes a TEXT_VIEW_FACING marker showing live pipeline statistics
for the camera + LiDAR + YOLO perception system. Demonstrates
sensor co-operation numerically when 3D fusion markers are blocked
by emulation latency.

Author: Subramanian
"""

from collections import deque
import time

import rospy
from sensor_msgs.msg import Image, PointCloud2
from visualization_msgs.msg import Marker
from ultralytics_ros.msg import YoloResult


class PipelineStatusNode:
    def __init__(self):
        rospy.init_node("pipeline_status_node", anonymous=False)

        # Rolling-window stamps for FPS calculation
        self.cam_stamps   = deque(maxlen=20)
        self.lidar_stamps = deque(maxlen=20)
        self.yolo_stamps  = deque(maxlen=10)

        # Latest message timestamps for sync gap calculation
        self.last_cam_stamp   = None
        self.last_lidar_stamp = None
        self.last_yolo_stamp  = None

        # Latest detections snapshot
        self.last_detections = {}
        self.frame_count = 0

        # Subscribers
        rospy.Subscriber("/kitti/camera_color_left/image_raw",
                         Image, self.on_camera, queue_size=1)
        rospy.Subscriber("/kitti/velo/pointcloud",
                         PointCloud2, self.on_lidar, queue_size=1)
        rospy.Subscriber("/yolo_result",
                         YoloResult, self.on_yolo, queue_size=1)

        # Publisher — RViz Marker (TEXT_VIEW_FACING)
        self.pub = rospy.Publisher("/pipeline_status",
                                   Marker, queue_size=1)

        # Tick at 5 Hz
        self.timer = rospy.Timer(rospy.Duration(0.2), self.publish_status)

        rospy.loginfo("[pipeline_status] ready — publishing on /pipeline_status")

    # ------------------------------------------------------------
    # Subscriber callbacks
    # ------------------------------------------------------------
    def on_camera(self, msg):
        now = time.time()
        self.cam_stamps.append(now)
        self.last_cam_stamp = msg.header.stamp.to_sec()

    def on_lidar(self, msg):
        now = time.time()
        self.lidar_stamps.append(now)
        self.last_lidar_stamp = msg.header.stamp.to_sec()

    def on_yolo(self, msg):
        now = time.time()
        self.yolo_stamps.append(now)
        self.last_yolo_stamp = msg.header.stamp.to_sec()
        self.frame_count += 1

        # Count detections per class (top 4 most common in KITTI)
        counts = {}
        for det in (msg.detections.detections or []):
            if not det.results:
                continue
            cid = int(det.results[0].id)
            name = {0: "person", 1: "bicycle", 2: "car",
                    3: "motorcycle", 5: "bus", 7: "truck"}.get(cid, "other")
            counts[name] = counts.get(name, 0) + 1
        self.last_detections = counts

    # ------------------------------------------------------------
    # FPS helpers
    # ------------------------------------------------------------
    @staticmethod
    def fps_from_deque(d):
        if len(d) < 2:
            return 0.0
        span = d[-1] - d[0]
        return (len(d) - 1) / span if span > 0 else 0.0

    # ------------------------------------------------------------
    # Build and publish the status marker
    # ------------------------------------------------------------
    def publish_status(self, _event):
        cam_fps   = self.fps_from_deque(self.cam_stamps)
        lidar_fps = self.fps_from_deque(self.lidar_stamps)
        yolo_fps  = self.fps_from_deque(self.yolo_stamps)

        # Sync gap = |last camera msg stamp - last lidar msg stamp|
        if self.last_cam_stamp and self.last_lidar_stamp:
            gap = abs(self.last_lidar_stamp - self.last_cam_stamp)
            gap_str = f"{gap:.2f}s"
        else:
            gap_str = "n/a"

        det_total = sum(self.last_detections.values())
        det_breakdown = ", ".join(
            f"{k}:{v}" for k, v in sorted(self.last_detections.items())
        ) or "none"

        text = (
            f"=== YOLO + LiDAR Pipeline ===\n"
            f"Frame #:        {self.frame_count}\n"
            f"Camera FPS:     {cam_fps:5.2f} Hz\n"
            f"LiDAR FPS:      {lidar_fps:5.2f} Hz\n"
            f"YOLO FPS:       {yolo_fps:5.2f} Hz\n"
            f"Cam-LiDAR gap:  {gap_str}\n"
            f"Detections:     {det_total}\n"
            f"  {det_breakdown}"
        )

        m = Marker()
        m.header.frame_id = "velo_link"
        m.header.stamp = rospy.Time.now()
        m.ns = "pipeline_status"
        m.id = 0
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD

        # Position the text in front of the LiDAR, elevated, off to the left
        m.pose.position.x = 5.0
        m.pose.position.y = 8.0
        m.pose.position.z = 4.0
        m.pose.orientation.w = 1.0

        m.scale.z = 0.8        # text height in meters
        m.color.r = 1.0
        m.color.g = 1.0
        m.color.b = 0.0
        m.color.a = 1.0

        m.text = text
        m.lifetime = rospy.Duration(1.0)

        self.pub.publish(m)


if __name__ == "__main__":
    try:
        PipelineStatusNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
