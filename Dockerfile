# hmip_ros (ICRA 2024): 3D vector field + gaze fusion for hand motion intention
# prediction, ROS 1 Noetic. Replication image with a headless, self-terminating demo.
#
# Build:   docker build -t osrr/maleenj__hmip_ros:demo .
#
# Run the demo (CPU only). Replays synthetic minimum-jerk reaches towards the four
# targets of config/object_locations_dataset01.yaml plus synthetic gaze fixations,
# through the unmodified predict_hand_vf / predict_gaze / predict_nbc nodes, and
# prints per-trial predictions and a final "[demo] RESULT: PASS|FAIL" line:
#          docker run --rm --cpus=3 osrr/maleenj__hmip_ros:demo
#
# Options (environment variables):
#          HMIP_TRIALS=3        reaches per target and gaze condition (default 3)
#          HMIP_OUT_DIR=/out    also write predictions.csv / summary.txt there
#                               (default: a fresh tempfile directory)
#
# The mediapipe-based trackers (hand_gaze_trackers) are built but not runnable here: they need
# a camera or the authors' rosbag (no longer downloadable) and a mediapipe release with the
# legacy mp.solutions API for Python 3.8, which PyPI no longer serves.
#
# Keep the per-trial CSV on the host:
#          docker run --rm --cpus=3 -e HMIP_OUT_DIR=/out -v "$PWD/out":/out osrr/maleenj__hmip_ros:demo

FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive \
    MAKEFLAGS=-j3

RUN apt-get update && apt-get install -y --no-install-recommends \
        python-is-python3 python3-scipy python3-numpy python3-yaml python3-matplotlib \
        ros-noetic-tf ros-noetic-cv-bridge ros-noetic-trajectory-msgs \
        ros-noetic-moveit-msgs ros-noetic-visualization-msgs ros-noetic-nav-msgs \
        ros-noetic-sensor-msgs ros-noetic-geometry-msgs ros-noetic-rosbag \
    && rm -rf /var/lib/apt/lists/*

# python-is-python3: the nodes use '#!/usr/bin/env python' (no 'python' on focal).
# Not installed: mediapipe for the optional hand_gaze_trackers. Every mediapipe release
# that still has the legacy mp.solutions API and a Python 3.8 (Noetic) wheel has been
# removed from PyPI (only 0.10.30+, without mp.solutions, remains installable).

RUN useradd -m -u 1000 hmip
COPY --chown=hmip:hmip . /catkin_ws/src/hmip_ros
RUN chown hmip:hmip /catkin_ws
USER hmip
WORKDIR /catkin_ws
RUN . /opt/ros/noetic/setup.sh && catkin_make -j3

ENV ROS_HOME=/home/hmip/.ros
ENTRYPOINT ["/catkin_ws/src/hmip_ros/docker/entrypoint.sh"]
CMD ["/catkin_ws/src/hmip_ros/docker/run_demo.sh"]
