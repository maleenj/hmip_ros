#!/bin/bash
# Headless demo: launches the three unmodified hmip_framework predictor nodes
# (docker/demo.launch), then docker/synthetic_reach.py publishes synthetic hand
# trajectories and gaze rays on the tracker topics and scores the predictions.
set -e
source /opt/ros/noetic/setup.bash
source /catkin_ws/devel/setup.bash
HERE="$(cd "$(dirname "$0")" && pwd)"
OBJECTS="$(rospack find hmip_framework)/config/object_locations_dataset01.yaml"

roslaunch "$HERE/demo.launch" objects:="$OBJECTS" &
LAUNCH_PID=$!
trap 'kill -INT "$LAUNCH_PID" 2>/dev/null; wait "$LAUNCH_PID" 2>/dev/null || true' EXIT

# wait until the three predictor nodes are registered
for _ in $(seq 1 60); do
    n=$(rosnode list 2>/dev/null | grep -c -E '^/predict_(hand_vf|gaze|nbc)$' || true)
    [ "$n" -eq 3 ] && break
    sleep 1
done
rosnode list
if [ "$n" -ne 3 ]; then
    echo "[demo] predictor nodes did not start"
    echo "[demo] RESULT: FAIL"
    exit 1
fi

python3 "$HERE/synthetic_reach.py" --objects "$OBJECTS" --trials "${HMIP_TRIALS:-3}"
