# rl driver with numpy inference and gap-follow safety fallback
#
# deploy by running:
#   python -m rl_training.export_weights best_model/best_model.zip --algo ppo
# creates drivers/rl_weights.npz which this loads at startup

import math
import os
import numpy as np

_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "rl_weights.npz")
_weights_loaded = False
_layers = []

# defaults (overridden by metadata in rl_weights.npz when present)
STEER_MAX = 1.0
MIN_SPEED = 0.0
MAX_SPEED = 20.0
MAX_RANGE = 20.0
ACTION_REPEAT = 5
TIMESTEP = 0.004
_ACTIVATION = "relu"
_SQUASH_OUTPUT = True
_OBS_MEAN = None
_OBS_VAR = None

if os.path.exists(_WEIGHTS_PATH):
    _w = np.load(_WEIGHTS_PATH, allow_pickle=False)
    if "meta_num_layers" in _w.files:
        n_layers = int(_w["meta_num_layers"])
        for i in range(n_layers):
            _layers.append((_w[f"layer_{i}_weight"], _w[f"layer_{i}_bias"]))
        _ACTIVATION = str(_w["meta_activation"]) if "meta_activation" in _w.files else "relu"
        _SQUASH_OUTPUT = bool(_w["meta_squash_output"]) if "meta_squash_output" in _w.files else True
        if "meta_max_speed" in _w.files:
            MAX_SPEED = float(_w["meta_max_speed"])
        if "meta_min_speed" in _w.files:
            MIN_SPEED = float(_w["meta_min_speed"])
        if "meta_steer_max" in _w.files:
            STEER_MAX = float(_w["meta_steer_max"])
        if "meta_max_range" in _w.files:
            MAX_RANGE = float(_w["meta_max_range"])
        if "meta_action_repeat" in _w.files:
            ACTION_REPEAT = int(_w["meta_action_repeat"])
        if "meta_timestep" in _w.files:
            TIMESTEP = float(_w["meta_timestep"])
    else:
        # legacy SAC export format
        _keys = sorted(_w.files)
        _weight_keys = [k for k in _keys if "weight" in k]
        _bias_keys = [k for k in _keys if "bias" in k]
        for wk, bk in zip(_weight_keys, _bias_keys):
            _layers.append((_w[wk], _w[bk]))

    if "obs_mean" in _w.files and "obs_var" in _w.files:
        _OBS_MEAN = _w["obs_mean"]
        _OBS_VAR = _w["obs_var"]

    _weights_loaded = True
    print(
        f"[rl_driver] Loaded {len(_layers)} layers from {_WEIGHTS_PATH} "
        f"(act={_ACTIVATION}, squash={_SQUASH_OUTPUT}, max_speed={MAX_SPEED}, "
        f"steer_max={STEER_MAX}, repeat={ACTION_REPEAT})"
    )
else:
    print(f"[rl_driver] WARNING: No weights at {_WEIGHTS_PATH} — using gap-follow only")


def _angle_wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _activate(x):
    if _ACTIVATION == "tanh":
        return np.tanh(x)
    if _ACTIVATION == "elu":
        return np.where(x > 0, x, np.exp(x) - 1.0)
    return np.maximum(0.0, x)


def _forward(obs):
    x = obs
    if _OBS_MEAN is not None and _OBS_VAR is not None:
        x = np.clip((x - _OBS_MEAN) / np.sqrt(_OBS_VAR + 1e-8), -10.0, 10.0)
    for i, (W, b) in enumerate(_layers):
        x = W @ x + b
        if i < len(_layers) - 1:
            x = _activate(x)
    if _SQUASH_OUTPUT:
        return np.tanh(x)
    return np.clip(x, -1.0, 1.0)


def _preprocess(ranges, state, prev_steer_norm, wz):
    # matches racing_env.py and racing_env_warp.py:
    #   [0:90]  lidar / MAX_RANGE  (-1 no-hit -> MAX_RANGE)
    #   [90]    body-frame forward vel / MAX_SPEED
    #   [91]    body-frame lateral vel / MAX_SPEED
    #   [92]    finite-difference yaw rate / pi
    #   [93]    previous steering command [-1, 1]
    lidar = np.asarray(ranges, dtype=np.float32)
    lidar = np.where(lidar < 0.0, MAX_RANGE, lidar)
    lidar = np.clip(lidar, 0.0, MAX_RANGE) / MAX_RANGE

    yaw = float(state.yaw)
    world_vx = float(state.velocity[0])
    world_vy = float(state.velocity[1])
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    body_vx = cos_y * world_vx + sin_y * world_vy
    body_vy = -sin_y * world_vx + cos_y * world_vy

    obs = np.concatenate([
        lidar,
        np.array(
            [body_vx / MAX_SPEED, body_vy / MAX_SPEED, wz / math.pi, prev_steer_norm],
            dtype=np.float32,
        ),
    ])
    return np.clip(obs, -1.0, 1.0)


def _scale_action(raw_action):
    # matches racing_env.py and racing_env_warp.py:
    #   steering in [-STEER_MAX, STEER_MAX]
    #   speed    in [MIN_SPEED, MAX_SPEED]
    a0 = float(np.clip(raw_action[0], -1.0, 1.0))
    a1 = float(np.clip(raw_action[1], -1.0, 1.0))
    steering = a0 * STEER_MAX
    speed = MIN_SPEED + (a1 + 1.0) / 2.0 * (MAX_SPEED - MIN_SPEED)
    return steering, speed


def _gap_follow(ranges):
    r = np.asarray(ranges, dtype=np.float32)
    r = np.where(r < 0.0, MAX_RANGE, r)
    n = len(r)

    front_start = max(n // 4, 0)
    front_end = min(3 * n // 4, n)
    front = r[front_start:front_end]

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
        self._prev_yaw = None
        self._step_count = 0
        self._held_speed = 0.0
        self._held_steering = 0.0

    def process_lidar(self, ranges, state):
        if not _weights_loaded:
            return _gap_follow(ranges)

        if self._step_count % ACTION_REPEAT == 0:
            yaw = float(state.yaw)
            if self._prev_yaw is None:
                wz = 0.0
            else:
                dt = ACTION_REPEAT * TIMESTEP
                wz = _angle_wrap(yaw - self._prev_yaw) / dt
            self._prev_yaw = yaw

            obs = _preprocess(ranges, state, self.prev_raw_steer, wz)
            raw_action = _forward(obs)
            self.prev_raw_steer = float(np.clip(raw_action[0], -1.0, 1.0))
            steering, speed = _scale_action(raw_action)

            self._held_speed = speed
            self._held_steering = steering

        self._step_count += 1
        return self._held_speed, self._held_steering
