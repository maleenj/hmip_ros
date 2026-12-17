---
venue: ICRA
year: 2024
repo: maleenj__hmip_ros
url: https://github.com/maleenj/hmip_ros
commit: 92d67d9
paper: A 3D Vector Field and Gaze Data Fusion Framework for Hand Motion Intention Prediction in Human-Robot Collaboration
languages: Python
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, docker/entrypoint.sh, docker/run_demo.sh, docker/demo.launch, docker/synthetic_reach.py
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: synthetic
demo: unmodified predict_hand_vf / predict_gaze / predict_nbc nodes (dataset01 config) fed 24 synthetic minimum-jerk reaches + gaze rays (attentive / distracted), predictions scored at 50 % and end of reach
run_command: docker build -t osrr/maleenj__hmip_ros:demo . && docker run --rm --cpus=3 osrr/maleenj__hmip_ros:demo
result: partial
result_detail: "Synthetic reaches (authors' rosbag link dead): VF-only correct at 50 % of reach 24/24, at reach end 20/24; NBC fusion correct at 50 % and end 24/24 in both gaze conditions; 1466 VF / 466 gaze / 2240 NBC messages; [demo] RESULT: PASS; mediapipe trackers not run"
fixes: python-is-python3 (nodes use '#!/usr/bin/env python'); python3-matplotlib (imported by dynamic_target.py / vf_recognize.py); moveit/nav/visualization msgs for prediction_msgs; mediapipe dropped (no Python 3.8 wheel with mp.solutions left on PyPI); synthetic hand/gaze publisher replaces the unavailable Experiment01 rosbag
image_size: 3.1 GB
build_minutes: 6
work_minutes: 45
date: "2026-12-18"
---

## Summary

`hmip_ros` is the ROS 1 Noetic code of the ICRA 2024 hand-motion-intention-prediction
framework: a 3D vector-field (VF) node scoring hand trajectories against straight-line
fields towards each known object, a gaze node detecting fixations on objects, and a weighted
Naive Bayes Classifier (NBC) fusing both, with gaze weighted by (1 - stationary gaze entropy).
The image builds the three catkin packages and runs the three predictor nodes unmodified with
the parameters and `object_locations_dataset01.yaml` of `dataset_full_pipeline.launch`. The
authors' Experiment01 rosbag (a UTS SharePoint link in the wiki) returns 404, so a synthetic
publisher (`docker/synthetic_reach.py`) replaces the mediapipe trackers: noisy minimum-jerk
reaches from a home position to the four targets plus gaze rays (attentive = 80 % fixation on
the target, distracted = uniformly random target). The pipeline runs end to end and predicts
the correct target at 50 % of the reach in all 24 trials. Result is `partial`: the paper's
experiments on real recorded hand/gaze data could not be repeated, and the mediapipe trackers
cannot be installed for Python 3.8 any more.

## Repository

- `prediction_msgs/msg/Prediction.msg`: custom message.
- `hmip_framework/src/predict_hand_vf.py`, `predict_gaze.py`, `predict_nbc.py` + `include/hmip_framework/{vf3D_class,dynamic_target,vf_recognize}.py`: the method.
- `hmip_framework/config/object_locations*.yaml`: hand (`h`, m) and gaze (`g`) object locations.
- `hand_gaze_trackers`: mediapipe hand and face/iris trackers (camera input).
- No tests, no Docker, no bundled data. Data: one rosbag via a personal SharePoint link (now 404), "more datasets on request".

## Steps

1. Read README, wiki (cloned `hmip_ros.wiki.git`), launch files and the nodes. Tried the dataset link
   (with and without `download=1`): `404 FILE NOT FOUND`.
2. Wrote `Dockerfile` on `ros:noetic-ros-base-focal` with `catkin_make -j3` (MAKEFLAGS=-j3) and a
   non-root user; container runs used `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void`.
3. First build: `pip install mediapipe==0.10.11` -> `from versions: none`; after upgrading pip:
   only 0.10.30+ (py3-none, without the legacy `mp.solutions` API used by the trackers) are
   available; all cp38 releases with `mp.solutions` have been removed from PyPI (0.10.15-0.10.21
   exist only for cp39+). Dropped mediapipe; the trackers are built but not run.
4. `prediction_msgs` built fine once `moveit_msgs`, `nav_msgs`, `visualization_msgs` were installed.
5. First demo run: all three nodes died with exit code 127 (`#!/usr/bin/env python`, no `python`
   on focal) -> `python-is-python3`. Added a check in `run_demo.sh` that fails if the nodes do not register.
6. Second run: `predict_hand_vf` died with `ModuleNotFoundError: No module named 'matplotlib'`
   (unused imports in `dynamic_target.py` / `vf_recognize.py`) -> `python3-matplotlib`.
7. Third run: full demo, PASS (below). The synthetic node encodes trial and time-in-reach in
   `time_from_start`, which `predict_hand_vf` copies into the prediction stamp, so VF predictions
   are attributed to the exact sample; NBC outputs (30 Hz timer) are attributed by arrival time.
   PASS criterion was fixed before the run: VF correct at reach end >= 75 % and NBC (attentive)
   correct at 50 % of reach >= 75 %.

## Result

```
[demo] targets (h, m): {'A': [0.222, 0.072, 0.45], 'B': [0.067, -0.066, 0.586], 'C': [-0.047, -0.041, 0.493], 'D': [-0.249, 0.016, 0.614]}
[demo] home position: [-0.002, 0.095, 0.686]
[demo] 24 reaches (3 per target and gaze condition)
[demo] trial 12 distracted target C: VF@50%=C VF@end=B NBC@50%=C NBC@end=C (VF msgs 22, NBC msgs 66, fused 60)
[demo] trial 17 attentive  target D: VF@50%=D VF@end=B NBC@50%=D NBC@end=D (VF msgs 21, NBC msgs 64, fused 60)
...
[demo] attentive  VF : correct@50% 100%  correct@end 83%  median stable-from 0.09 of reach (10/12 end correct)
[demo] attentive  NBC: correct@50% 100%  correct@end 100%  median stable-from 0.02 of reach (12/12 end correct)
[demo] distracted VF : correct@50% 100%  correct@end 83%  median stable-from 0.07 of reach (10/12 end correct)
[demo] distracted NBC: correct@50% 100%  correct@end 100%  median stable-from 0.07 of reach (12/12 end correct)
[demo] messages received: {'hand': 1466, 'comb': 2240, 'gaze': 466}
[demo] RESULT: PASS (VF correct at reach end 83%, NBC attentive correct at 50% 100%; pass needs both >= 75%)
```

The VF node kept up with the 20 Hz input on 3 CPUs (16-23 predictions per 16-24-sample reach).
The four VF misses are at the very end of the reach, where the min-jerk velocity drops to the
level of the added velocity noise (0.02 m/s).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/maleenj__hmip_ros.git
cd maleenj__hmip_ros
docker build -t osrr/maleenj__hmip_ros:demo .
docker run --rm --cpus=3 osrr/maleenj__hmip_ros:demo
# keep predictions.csv / summary.txt:
mkdir -p out && docker run --rm -e HMIP_OUT_DIR=/out -v "$PWD/out":/out osrr/maleenj__hmip_ros:demo
# more trials per target and condition:
docker run --rm -e HMIP_TRIALS=10 osrr/maleenj__hmip_ros:demo
```

## Limitations / notes

- Paper results (real recorded reaches, "correct before 50 % of the trajectory", gaze-entropy
  weighting under fatigue/inattention) are not reproduced: the only released dataset link is dead.
- Synthetic reaches are straight minimum-jerk lines, which is exactly the VF node's database model
  (field from the trajectory start to each target), so the task is easy; the distracted-gaze
  condition does not hurt NBC here because the hand evidence dominates. It exercises the code
  path, not the paper's accuracy claims.
- `hand_gaze_trackers` (mediapipe) are compiled but not run: no camera/bag, and no installable
  mediapipe with `mp.solutions` for Python 3.8 (Noetic). A Python 3.9+ venv with mediapipe 0.10.15-0.10.21 would be needed.
- Upstream observations: `hmip_framework/package.xml` build-depends on a nonexistent `usb_camera`
  package (fine with `catkin_make`, breaks `rosdep install`); `predict_hand_vf` republishes the
  previous trial's scores while the hand is at rest (`predict_hand_vf.py` lines 77-103: on reset
  `initialise_vectorfields()` clears the trajectory but not `score_list` / `max_score*`, which are
  then published, twice);
  `eyetracking_calibration.launch` / `gaze_prediction.launch` reference packages (`srabot_launch`,
  `srabot_perception`) not in the repo; `dynamic_target.py`/`vf_recognize.py` import matplotlib without using it.
- ROS 1: each container runs its own master on localhost.

## Reviewer note (2026-12-18)

Checked in the source and on PyPI:
- hmip_framework/package.xml:59 has `<build_depend>usb_camera</build_depend>`.
- eyetracking_calibration.launch and gaze_prediction.launch reference srabot_* packages that are not in the repo.
- The mediapipe claim holds. The PyPI JSON lists no mediapipe release with a cp38 Linux x86_64 wheel, and `pip download --python-version 38 mediapipe==0.10.11` finds no distribution. So the mp.solutions trackers can't be installed on Noetic's Python 3.8 from PyPI.
- Only untracked files were added to the repo.

The result stays partial: the input is synthetic straight-line reaches that suit the vector-field method, the trackers were not run, and the paper's numbers from real recordings were not compared.
