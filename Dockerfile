# Subramanian's ROS Noetic workspace for KITTI YOLO+LiDAR project
# Base: ROS Noetic desktop-full on Ubuntu 20.04 (linux/amd64 — required for Apple Silicon)
FROM osrf/ros:noetic-desktop-full

ENV DEBIAN_FRONTEND=noninteractive
ENV DISABLE_ROS1_EOL_WARNINGS=1
ENV LIBGL_ALWAYS_SOFTWARE=1
ENV DISPLAY=:1

# System packages: ROS deps, build tools, VNC stack
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      git \
      git-lfs \
      tigervnc-standalone-server \
      xterm \
      openbox \
      python3-pip \
      python3-catkin-tools \
      ros-noetic-vision-msgs \
      ros-noetic-image-view \
      ros-noetic-pcl-ros \
      libgl1-mesa-dri \
      mesa-utils \
      vim \
      less \
    && git lfs install --system \
    && rm -rf /var/lib/apt/lists/*

# Python packages: YOLO inference + ONNX/quantization toolchain
RUN pip3 install --no-cache-dir --upgrade pip \
    && pip3 install --no-cache-dir \
        ultralytics \
        torch \
        torchvision \
        opencv-python-headless \
        onnx \
        onnxruntime \
        matplotlib \
        pandas

# Auto-source ROS and the workspace in every new shell
RUN echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc \
    && echo "[ -f /root/subramanian_ws/devel/setup.bash ] && source /root/subramanian_ws/devel/setup.bash" >> /root/.bashrc \
    && echo "export DISPLAY=:1" >> /root/.bashrc \
    && echo "export LIBGL_ALWAYS_SOFTWARE=1" >> /root/.bashrc

# VNC password file — change "ros123" if you want a different password
RUN mkdir -p /root/.vnc \
    && printf '\x71\x39\x53\x71\xb1\x95\x6f\x2a' > /root/.vnc/passwd \
    && chmod 600 /root/.vnc/passwd

WORKDIR /root/subramanian_ws

CMD ["/bin/bash"]