# rl driver with numpy inference and gap-follow safety fallback
#
# deploy by running:
#   python -m rl_training.export_weights best_model/best_model.zip
# creates drivers/rl_weights.npz which this loads at startup

import os
import numpy as np

_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "rl_weights.npz")
_weights_loaded = False
_layers = []

if os.path.exists(_WEIGHTS_PATH):
    _w = np.load(_WEIGHTS_PATH)
    _keys = sorted(_w.files)
    _weight_keys = [k for k in _keys if "weight" in k]
    _bias_keys = [k for k in _keys if "bias" in k]
    for wk, bk in zip(_weight_keys, _bias_keys):
        _layers.append((_w[wk], _w[bk]))
    _weights_loaded = True
    print(f"[rl_driver] Loaded {len(_layers)} layers from {_WEIGHTS_PATH}")
else:
    print(f"[rl_driver] WARNING: No weights at {_WEIGHTS_PATH} — using gap-follow only")

# must match training env
STEER_MAX = 1.0
MAX_SPEED = 20.0
MAX_RANGE = 10.0
ACTION_REPEAT = 20
LIDAR_LOOKAHEAD = 1
CORNER_BRAKE_DIST = 1.0
CORNER_MIN_SPEED = 1.5


def _relu(x):
    return np.maximum(0, x)


def _forward(obs):
    x = obs
    for i, (W, b) in enumerate(_layers):
        x = W @ x + b
        if i < len(_layers) - 1:
            x = _relu(x)
    return np.tanh(x)  # SAC squashing


def _preprocess(ranges, state, prev_steer_norm, prev_lidar=None):
    # must match racing_env_warp.py _build_obs():
    #   [0:90]  lidar / MAX_RANGE
    #   [90]    body-frame forward vel / max_speed
    #   [91]    body-frame lateral vel / max_speed
    #   [92]    yaw rate / pi
    #   [93]    previous steering command [-1, 1]
    lidar = np.array(ranges, dtype=np.float32)
    lidar = np.where(lidar < 0, MAX_RANGE, lidar)
    if prev_lidar is not None:
        saturated = lidar >= MAX_RANGE
        lidar[saturated] = prev_lidar[saturated]
    lidar = np.clip(lidar, 0.0, MAX_RANGE) / MAX_RANGE
    if LIDAR_LOOKAHEAD != 0:
        lidar = np.roll(lidar, -LIDAR_LOOKAHEAD)

    # rotate world-frame velocity into body frame
    yaw = state.yaw
    world_vx = state.velocity[0]
    world_vy = state.velocity[1]
    body_vx = np.cos(yaw) * world_vx + np.sin(yaw) * world_vy
    body_vy = -np.sin(yaw) * world_vx + np.cos(yaw) * world_vy

    wz = float(state.velocity[5]) / np.pi if len(state.velocity) >= 6 else 0.0

    obs = np.concatenate([
        lidar,
        [body_vx / MAX_SPEED, body_vy / MAX_SPEED, wz, prev_steer_norm],
    ]).astype(np.float32)
    return np.clip(obs, -1.0, 1.0)


def _scale_action(raw_action):
    # must match training env:
    #   steering = action[0] * STEER_MAX
    #   speed = action[1] < 0 ? action[1] : action[1] * MAX_SPEED
    steering = float(raw_action[0]) * STEER_MAX
    a1 = float(raw_action[1])
    speed = a1 if a1 < 0 else a1 * MAX_SPEED
    return steering, speed


def _gap_follow(ranges):
    r = np.array(ranges, dtype=np.float32)
    n = len(r)

    # front sector roughly +-45 degrees
    front_start = max(n // 4, 0)
    front_end = min(3 * n // 4, n)
    front = r[front_start:front_end]

    # largest contiguous gap above threshold
    threshold = 1.0
    safe = front > threshold
    max_start, max_len, cur_start, cur_len = 0, 0, 0, 0
    for i in range(len(safe)):
        if safe[i]:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > max_len:
                max_start, max_len = cur_start, cur_len
        else:
            cur_len = 0

    if max_len == 0:
        best_idx = int(np.argmax(front))
    else:
        best_idx = max_start + max_len // 2

    center = len(front) // 2
    angle_per_idx = np.pi / len(front)
    steering = float(best_idx - center) * angle_per_idx

    front_dist = float(r[n // 2]) if n > 0 else 2.0
    speed = float(np.clip(front_dist * 0.8, 0.5, 4.0))

    return speed, steering


class Driver:
    def __init__(self):
        self.prev_raw_steer = 0.0
        self._step_count = 0
        self._held_speed = 0.0
        self._held_steering = 0.0
        self._prev_lidar = None

    def process_lidar(self, ranges, state):
        if not _weights_loaded:
            return _gap_follow(ranges)

        # recompute action every ACTION_REPEAT steps (matches training)
        if self._step_count % ACTION_REPEAT == 0:
            obs = _preprocess(ranges, state, self.prev_raw_steer, self._prev_lidar)
            raw_lidar = np.array(ranges, dtype=np.float32)
            raw_lidar = np.where(raw_lidar < 0, MAX_RANGE, raw_lidar)
            valid = raw_lidar < MAX_RANGE
            if self._prev_lidar is None:
                self._prev_lidar = np.clip(raw_lidar, 0.0, MAX_RANGE)
            else:
                self._prev_lidar[valid] = raw_lidar[valid]
            raw_action = _forward(obs)
            self.prev_raw_steer = float(raw_action[0])
            steering, speed = _scale_action(raw_action)

            # corner braking
            n = len(ranges)
            front_sector = raw_lidar[n // 4 : 3 * n // 4]
            front_min = float(np.min(front_sector))
            if front_min < CORNER_BRAKE_DIST:
                frac = front_min / CORNER_BRAKE_DIST
                max_allowed = CORNER_MIN_SPEED + frac * (MAX_SPEED - CORNER_MIN_SPEED)
                speed = min(speed, max_allowed)

            self._held_speed = speed
            self._held_steering = steering

        self._step_count += 1
        return self._held_speed, self._held_steering
