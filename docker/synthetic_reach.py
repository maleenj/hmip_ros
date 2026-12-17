#!/usr/bin/env python3
"""Synthetic hand/gaze source and scorer for the hmip_framework predictor nodes.

The authors' rosbag (Experiment01) is no longer downloadable, so this node stands in
for the mediapipe trackers. It publishes, in real time at 20 Hz:

* /hand_tracker/hand_traj (JointTrajectoryPoint): noisy minimum-jerk reaches from a
  home position to one of the configured targets ("h" entries), followed by a rest
  with zero velocity (which resets the vector fields and the gaze statistics);
* /gaze_tracker/gaze_traj (JointTrajectoryPoint): eye position (positions) and gaze
  direction (velocities) rays towards the configured gaze targets ("g" entries).
  "attentive" trials fixate the reach target 80 % of the time, "distracted" trials
  fixate a uniformly random target.

It listens to /predict_hand_vf/prediction (vector-field only) and
/predict_nbc/comb_prediction (NBC fusion of hand and gaze) and reports, per trial,
whether the prediction at 50 % of the reach and at the end of the reach is the true
target, and the earliest fraction of the reach from which the prediction stays correct.
"""
import argparse
import csv
import os
import random
import tempfile
import threading

import numpy as np
import rospy
import yaml
from prediction_msgs.msg import Prediction
from trajectory_msgs.msg import JointTrajectoryPoint

RATE_HZ = 20.0
REST_S = 1.0
REST_OFFSET = 50.0   # stamp offset that marks rest-phase samples
TRIAL_STRIDE = 100.0  # stamp = trial * TRIAL_STRIDE + time within trial


def min_jerk(x0, xa, tau):
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4
    return x0 + (xa - x0) * s, (xa - x0) * ds


def rotate_small(v, sigma_rad, rng):
    """Perturb direction v by a random rotation of about sigma_rad."""
    n = v / np.linalg.norm(v)
    perp = rng.normal(size=3)
    perp -= perp.dot(n) * n
    perp /= np.linalg.norm(perp)
    ang = abs(rng.normal(scale=sigma_rad))
    return np.cos(ang) * n + np.sin(ang) * perp


def to_duration(t):
    return rospy.Duration.from_sec(t)


class Scorer:
    def __init__(self):
        self.lock = threading.Lock()
        self.hand = {}   # trial -> list of (frac, label)
        self.comb = {}   # trial -> list of (frac, label, source)
        self.window = None  # (trial, t_start, duration) of the active reach
        self.counts = {'hand': 0, 'comb': 0, 'gaze': 0}
        rospy.Subscriber('/predict_hand_vf/prediction', Prediction, self.hand_cb, queue_size=200)
        rospy.Subscriber('/predict_nbc/comb_prediction', Prediction, self.comb_cb, queue_size=200)
        rospy.Subscriber('/predict_gaze/prediction', Prediction, self.gaze_cb, queue_size=200)
        self.durations = {}

    def hand_cb(self, msg):
        s = msg.header.stamp.to_sec()
        trial = int(s // TRIAL_STRIDE)
        r = s - trial * TRIAL_STRIDE
        with self.lock:
            self.counts['hand'] += 1
            if r < REST_OFFSET and trial in self.durations:
                self.hand.setdefault(trial, []).append((r / self.durations[trial], msg.best_label))

    def comb_cb(self, msg):
        now = rospy.get_time()
        with self.lock:
            self.counts['comb'] += 1
            if self.window is None:
                return
            trial, t0, dur = self.window
            frac = (now - t0) / dur
            if 0.0 <= frac <= 1.0:
                self.comb.setdefault(trial, []).append((frac, msg.best_label, msg.header.frame_id))

    def gaze_cb(self, _msg):
        with self.lock:
            self.counts['gaze'] += 1


def label_at(preds, frac):
    """Latest predicted label at or before the given fraction of the reach."""
    before = [p for p in sorted(preds, key=lambda p: p[0]) if p[0] <= frac]
    return before[-1][1] if before else '-'


def evaluate(preds, target):
    """Return (correct_at_50, correct_at_end, earliest_stable_frac) for one trial."""
    if not preds:
        return False, False, None
    preds = sorted(preds, key=lambda p: p[0])
    upto50 = [p for p in preds if p[0] <= 0.5]
    at50 = bool(upto50) and upto50[-1][1] == target
    at_end = preds[-1][1] == target
    stable = None
    for p in reversed(preds):
        if p[1] != target:
            break
        stable = p[0]
    return at50, at_end, stable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--objects', required=True)
    ap.add_argument('--trials', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(rospy.myargv()[1:])

    with open(args.objects) as f:
        objects = yaml.safe_load(f)['object_locations']
    ids = [o['id'] for o in objects]
    H = np.array([o['h'] for o in objects], dtype=float)
    G = np.array([o['g'] for o in objects], dtype=float)

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    rospy.init_node('synthetic_reach')
    hand_pub = rospy.Publisher('/hand_tracker/hand_traj', JointTrajectoryPoint, queue_size=50)
    gaze_pub = rospy.Publisher('/gaze_tracker/gaze_traj', JointTrajectoryPoint, queue_size=50)
    scorer = Scorer()
    rospy.sleep(2.0)

    home = H.mean(axis=0) + np.array([0.0, 0.10, 0.15])
    eye = np.zeros(3)
    rate = rospy.Rate(RATE_HZ)

    def publish_hand(pos, vel, stamp):
        m = JointTrajectoryPoint()
        m.positions = [float(v) for v in pos]
        m.velocities = [float(v) for v in vel]
        m.time_from_start = to_duration(stamp)
        hand_pub.publish(m)

    def publish_gaze(target_idx, stamp):
        x = eye + rng.normal(scale=1.0, size=3)
        d = rotate_small(G[target_idx] - x, np.deg2rad(1.5), rng)
        m = JointTrajectoryPoint()
        m.positions = [float(v) for v in x]
        m.velocities = [float(v) for v in d]
        m.time_from_start = to_duration(stamp)
        gaze_pub.publish(m)

    plan = [(c, k) for c in ('attentive', 'distracted') for k in range(len(ids))
            for _ in range(args.trials)]
    random.shuffle(plan)

    print('[demo] targets (h, m):', {i: list(np.round(h, 3)) for i, h in zip(ids, H)})
    print('[demo] home position:', list(np.round(home, 3)))
    print(f'[demo] {len(plan)} reaches ({args.trials} per target and gaze condition)')

    rows = []
    for trial, (cond, k) in enumerate(plan, start=1):
        x0 = home + rng.normal(scale=0.01, size=3)
        xa = H[k]
        dur = float(rng.uniform(0.8, 1.2))
        with scorer.lock:
            scorer.durations[trial] = dur
        # rest at home: zero velocity resets the hand VF node and the NBC gaze counts
        t = 0.0
        while t < REST_S and not rospy.is_shutdown():
            publish_hand(x0, [0, 0, 0], trial * TRIAL_STRIDE + REST_OFFSET + t)
            t += 1.0 / RATE_HZ
            rate.sleep()
        fix = k
        t0 = rospy.get_time()
        with scorer.lock:
            scorer.window = (trial, t0, dur)
        n = int(round(dur * RATE_HZ))
        for i in range(1, n + 1):
            tau = i / n
            pos, vel = min_jerk(x0, xa, tau)
            vel = vel / dur
            pos = pos + rng.normal(scale=0.003, size=3)
            vel = vel + rng.normal(scale=0.02, size=3)
            publish_hand(pos, vel, trial * TRIAL_STRIDE + tau * dur)
            if (i - 1) % 4 == 0:  # new fixation every 0.2 s
                if cond == 'attentive':
                    fix = k if rng.random() < 0.8 else int(rng.integers(len(ids)))
                else:
                    fix = int(rng.integers(len(ids)))
            publish_gaze(fix, trial * TRIAL_STRIDE + tau * dur)
            rate.sleep()
        rospy.sleep(0.15)  # let the last predictions arrive
        with scorer.lock:
            scorer.window = None
            hp = list(scorer.hand.get(trial, []))
            cp = list(scorer.comb.get(trial, []))
        h50, hend, hst = evaluate(hp, ids[k])
        c50, cend, cst = evaluate(cp, ids[k])
        gaze_used = sum(1 for p in cp if p[2] == 'combined')
        print(f'[demo] trial {trial:2d} {cond:10s} target {ids[k]}: '
              f'VF@50%={label_at(hp, 0.5)} VF@end={label_at(hp, 1.0)} '
              f'NBC@50%={label_at(cp, 0.5)} NBC@end={label_at(cp, 1.0)} '
              f'(VF msgs {len(hp)}, NBC msgs {len(cp)}, fused {gaze_used})')
        rows.append(dict(trial=trial, condition=cond, target=ids[k], duration=round(dur, 3),
                         vf_at50=h50, vf_end=hend, vf_stable_from=hst,
                         nbc_at50=c50, nbc_end=cend, nbc_stable_from=cst,
                         vf_msgs=len(hp), nbc_msgs=len(cp), nbc_fused_msgs=gaze_used))
        if rospy.is_shutdown():
            break

    # final rest so that nodes see the hand stop
    for _ in range(int(REST_S * RATE_HZ)):
        publish_hand(home, [0, 0, 0], 0.0)
        rate.sleep()

    out_dir = os.environ.get('HMIP_OUT_DIR') or tempfile.mkdtemp(prefix='hmip_demo_')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'predictions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = []
    summary = {}
    for cond in ('attentive', 'distracted'):
        rs = [r for r in rows if r['condition'] == cond]
        if not rs:
            continue
        for key in ('vf', 'nbc'):
            a50 = np.mean([r[f'{key}_at50'] for r in rs])
            aend = np.mean([r[f'{key}_end'] for r in rs])
            st = [r[f'{key}_stable_from'] for r in rs if r[f'{key}_stable_from'] is not None]
            med = float(np.median(st)) if st else float('nan')
            summary[(cond, key)] = (a50, aend)
            lines.append(f'[demo] {cond:10s} {key.upper():3s}: correct@50% {a50:.0%}  '
                         f'correct@end {aend:.0%}  median stable-from {med:.2f} of reach '
                         f'({len(st)}/{len(rs)} end correct)')
    with scorer.lock:
        counts = dict(scorer.counts)
    lines.append(f'[demo] messages received: {counts}')
    for line in lines:
        print(line)
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'[demo] wrote {out_dir}/predictions.csv and summary.txt')

    vf_end = np.mean([r['vf_end'] for r in rows])
    nbc_att50 = summary.get(('attentive', 'nbc'), (0, 0))[0]
    ok = counts['hand'] > 0 and counts['comb'] > 0 and counts['gaze'] > 0 \
        and vf_end >= 0.75 and nbc_att50 >= 0.75
    print(f'[demo] RESULT: {"PASS" if ok else "FAIL"} '
          f'(VF correct at reach end {vf_end:.0%}, NBC attentive correct at 50% {nbc_att50:.0%}; '
          f'pass needs both >= 75%)')


if __name__ == '__main__':
    main()
