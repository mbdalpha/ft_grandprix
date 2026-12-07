# headless gymnasium env wrapping the ft_grandprix mujoco sim
# runs physics without GUI — for RL training
# supports multi-track training via track_dirs param

import os
import math
import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


def _extract_path(svg_path, points=200):
    import xml.etree.ElementTree as ET
    import re
    import svg.path as svgp
    root = ET.parse(svg_path).getroot()
    ns = re.match(r"\{(.+)\}", root.tag)
    ns = "{" + ns.group(1) + "}" if ns else ""
    d = root.find(f"{ns}g").find(f"{ns}path").attrib["d"]
    p = svgp.parse_path(d)
    m = np.array([[c.real, c.imag] for c in (p.point(i / points) for i in range(points))])
    return m


def _quaternion_to_yaw(w, x, y, z):
    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(t3, t4)


def _euler_to_quat(yaw, pitch=0.0, roll=0.0):
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _angle_wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class FTGrandPrixEnv(gym.Env):
    # obs (94-dim):
    #   [0:90]  lidar distances (-1 no-hit -> MAX_RANGE), clipped and normalised to [0,1]
    #   [90]    body-frame forward velocity / max_speed
    #   [91]    body-frame lateral velocity / max_speed
    #   [92]    finite-difference yaw rate / pi
    #   [93]    last steering command [-1, 1]
    #
    # action (2-dim, each [-1, 1]):
    #   [0] steering  (scaled to [-steer_max, steer_max])
    #   [1] speed     (scaled linearly to [0, max_speed])

    metadata = {"render_modes": []}

    MAX_RANGE = 10.0
    STEER_MAX = 0.8
    MAX_SPEED = 20.0
    ACTION_REPEAT = 10        # 250Hz / 10 = 25Hz decisions (mushr timestep=0.004)
    MAX_EPISODE_STEPS = 2000  # 80s sim time at 25Hz
    OFF_TRACK_DIST = 1.6
    NO_PROGRESS_PATIENCE = 75

    def __init__(
        self,
        project_root=None,
        track="track",
        max_speed=None,
        steer_max=None,
        action_repeat=None,
        randomise_start=True,
        track_dirs=None,
    ):
        super().__init__()

        if project_root is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.project_root = project_root
        self.track = track
        self.randomise_start = randomise_start

        if max_speed is not None:
            self.MAX_SPEED = max_speed
        if steer_max is not None:
            self.STEER_MAX = steer_max
        if action_repeat is not None:
            self.ACTION_REPEAT = action_repeat

        self.track_dirs = track_dirs
        self._model_cache = {}
        self._current_track_name = None

        if track_dirs is not None and len(track_dirs) > 0:
            self._load_track(self._pick_track_name(track_dirs[0]))
        else:
            self._load_single_track()

        obs_dim = self.n_rangefinders + 4
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        self._closest_idx = 0
        self._prev_progress = 0.0
        self._prev_yaw = 0.0
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._step_count = 0
        self._no_progress_count = 0
        self._total_laps = 0
        self._lap_start_step = 0
        self._lap_times = []
        self._lap_progress_accumulated = 0.0

    def _pick_track_name(self, track_dir):
        return os.path.basename(track_dir.rstrip("/"))

    def _load_single_track(self):
        rendered_dir = os.path.join(self.project_root, "rendered")
        model_path = os.path.join(rendered_dir, "car_training.xml")
        if not os.path.exists(model_path):
            model_path = os.path.join(rendered_dir, "car.xml")
        meta_path = os.path.join(rendered_dir, "car_training.json")
        if not os.path.exists(meta_path):
            meta_path = os.path.join(rendered_dir, "car.json")

        with open(meta_path) as f:
            self.mjcf_meta = json.load(f)

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.n_rangefinders = self.mjcf_meta.get("rangefinders", 90)

        self._setup_ids()

        template_dir = os.path.join(self.project_root, "template")
        map_meta_path = os.path.join(rendered_dir, "chunks", "metadata.json")
        with open(map_meta_path) as f:
            self.map_meta = json.load(f)

        svg_path = os.path.join(template_dir, f"{self.track}-path.svg")
        self._load_raceline(svg_path)

        self._current_track_name = "__single__"

    def _load_track(self, track_name):
        if track_name == self._current_track_name:
            return

        if track_name in self._model_cache:
            cached = self._model_cache[track_name]
            self.model = cached["model"]
            self.data = mujoco.MjData(self.model)
            self.mjcf_meta = cached["mjcf_meta"]
            self.n_rangefinders = cached["n_rangefinders"]
            self.map_meta = cached["map_meta"]
            self.raceline = cached["raceline"]
            self.n_waypoints = cached["n_waypoints"]
            self.raceline_headings = cached["raceline_headings"]
            self.raceline_cum_dist = cached["raceline_cum_dist"]
            self.track_length = cached["track_length"]
            self._setup_ids()
            self._current_track_name = track_name
            return

        track_dir = None
        for td in self.track_dirs:
            if self._pick_track_name(td) == track_name:
                track_dir = td
                break
        if track_dir is None:
            raise ValueError(f"Track '{track_name}' not found in track_dirs")

        model_path = os.path.join(track_dir, "car_training.xml")
        if not os.path.exists(model_path):
            model_path = os.path.join(track_dir, "car.xml")

        meta_path = os.path.join(track_dir, "car_training.json")
        if not os.path.exists(meta_path):
            meta_path = os.path.join(track_dir, "car.json")

        with open(meta_path) as f:
            self.mjcf_meta = json.load(f)

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.n_rangefinders = self.mjcf_meta.get("rangefinders", 90)

        self._setup_ids()

        map_meta_path = os.path.join(track_dir, "chunks", "metadata.json")
        with open(map_meta_path) as f:
            self.map_meta = json.load(f)

        svg_path = os.path.join(track_dir, f"{track_name}-path.svg")
        self._load_raceline(svg_path)

        self._model_cache[track_name] = {
            "model": self.model,
            "mjcf_meta": self.mjcf_meta,
            "n_rangefinders": self.n_rangefinders,
            "map_meta": self.map_meta,
            "raceline": self.raceline,
            "n_waypoints": self.n_waypoints,
            "raceline_headings": self.raceline_headings,
            "raceline_cum_dist": self.raceline_cum_dist,
            "track_length": self.track_length,
        }
        self._current_track_name = track_name

    def _setup_ids(self):
        self.sensor_addrs = np.array([
            self.model.sensor_adr[self.model.sensor(f"rangefinder #0.#{j}").id]
            for j in range(self.n_rangefinders)
        ], dtype=np.int32)
        self.fwd_actuator = self.model.actuator("forward #0").id
        self.turn_actuator = self.model.actuator("turn #0").id

    def _load_raceline(self, svg_path):
        raw_path = _extract_path(svg_path, points=200)
        raw_path[:, 0] = raw_path[:, 0] / self.map_meta["width"] * self.map_meta["chunk_width"] * self.map_meta["scale"]
        raw_path[:, 1] = -raw_path[:, 1] / self.map_meta["height"] * self.map_meta["chunk_height"] * self.map_meta["scale"]
        self.raceline = raw_path
        self.n_waypoints = len(self.raceline)

        diffs = np.diff(self.raceline, axis=0, append=self.raceline[:1])
        self.raceline_headings = np.arctan2(diffs[:, 1], diffs[:, 0])

        seg_lens = np.linalg.norm(diffs, axis=1)
        self.raceline_cum_dist = np.concatenate([[0.0], np.cumsum(seg_lens)])
        self.track_length = float(self.raceline_cum_dist[-1])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if self.track_dirs is not None and len(self.track_dirs) > 0:
            track_dir = self.np_random.choice(self.track_dirs)
            track_name = self._pick_track_name(track_dir)
            self._load_track(track_name)

        mujoco.mj_resetData(self.model, self.data)

        if self.randomise_start:
            idx = int(self.np_random.integers(0, self.n_waypoints))
        else:
            idx = 10

        pos = self.raceline[idx]
        heading = float(self.raceline_headings[idx])
        quat = _euler_to_quat(heading)

        joint = self.data.joint("car #0")
        joint.qpos[:2] = pos
        joint.qpos[2] = 0.04
        joint.qpos[3:] = quat
        joint.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self._closest_idx = idx
        self._prev_progress = float(self.raceline_cum_dist[idx])
        self._prev_yaw = heading
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._step_count = 0
        self._no_progress_count = 0
        self._total_laps = 0
        self._lap_start_step = 0
        self._lap_times = []
        self._lap_progress_accumulated = 0.0

        return self._get_obs(wz=0.0), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        steering = float(action[0]) * self.STEER_MAX
        speed = (float(action[1]) + 1.0) / 2.0 * self.MAX_SPEED

        self.data.ctrl[self.fwd_actuator] = speed
        self.data.ctrl[self.turn_actuator] = steering

        # skip unused lidar raycasts on intermediate substeps (exact same physics)
        sensor_bit = int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        if self.ACTION_REPEAT > 1:
            self.model.opt.disableflags |= sensor_bit
            for _ in range(self.ACTION_REPEAT - 1):
                mujoco.mj_step(self.model, self.data)
            self.model.opt.disableflags &= ~sensor_bit
        mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        joint = self.data.joint("car #0")
        pos = joint.qpos[:2].copy()
        yaw = _quaternion_to_yaw(*joint.qpos[3:])
        vx = float(joint.qvel[0])
        vy = float(joint.qvel[1])

        dt = self.ACTION_REPEAT * float(self.model.opt.timestep)
        wz = _angle_wrap(yaw - self._prev_yaw) / dt
        self._prev_yaw = yaw

        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        body_vx = cos_y * vx + sin_y * vy

        nan_state = bool(np.isnan(pos).any() or np.isnan(vx) or np.isnan(vy))
        if nan_state:
            closest_idx, cte = self._closest_idx, self.OFF_TRACK_DIST + 1.0
            progress_delta = 0.0
            body_vx = 0.0
            wz = 0.0
            lap_completed = False
        else:
            closest_idx, cte = self._local_track_features(pos)
            self._closest_idx = closest_idx
            progress = float(self.raceline_cum_dist[closest_idx])
            progress_delta = progress - self._prev_progress

            lap_completed = False
            if progress_delta < -self.track_length / 2.0:
                progress_delta += self.track_length
                if self._lap_progress_accumulated > self.track_length * 0.8:
                    self._total_laps += 1
                    lap_completed = True
                    lap_steps = self._step_count - self._lap_start_step
                    lap_time = lap_steps * dt
                    self._lap_times.append(lap_time)
                    self._lap_start_step = self._step_count
                    self._lap_progress_accumulated = 0.0
            elif progress_delta > self.track_length / 2.0:
                progress_delta -= self.track_length

            if progress_delta > 0.0:
                self._lap_progress_accumulated += progress_delta
            self._prev_progress = progress

        off_track = nan_state or (cte > self.OFF_TRACK_DIST)
        if progress_delta <= 0.005:
            self._no_progress_count += 1
        else:
            self._no_progress_count = 0
        stuck = self._no_progress_count > self.NO_PROGRESS_PATIENCE
        timeout = self._step_count >= self.MAX_EPISODE_STEPS

        terminated = off_track or stuck
        truncated = timeout

        reward = self._compute_reward(
            progress_delta, cte, action, off_track, stuck, lap_completed,
        )

        self._prev_action = action.copy()
        obs = self._get_obs(wz=wz)

        info = {
            "progress_delta": progress_delta,
            "cte": cte,
            "speed": body_vx,
            "laps": self._total_laps,
            "lap_times": self._lap_times.copy(),
            "best_lap": min(self._lap_times) if self._lap_times else None,
            "off_track": off_track,
            "stuck": stuck,
        }
        return obs, float(reward), terminated, truncated, info

    def _get_obs(self, wz):
        lidar = self.data.sensordata[self.sensor_addrs].copy()
        lidar = np.where(lidar < 0.0, self.MAX_RANGE, lidar)
        lidar = np.clip(lidar, 0.0, self.MAX_RANGE) / self.MAX_RANGE

        joint = self.data.joint("car #0")
        yaw = _quaternion_to_yaw(*joint.qpos[3:])
        vx_w, vy_w = float(joint.qvel[0]), float(joint.qvel[1])
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        body_vx = (cos_y * vx_w + sin_y * vy_w) / self.MAX_SPEED
        body_vy = (-sin_y * vx_w + cos_y * vy_w) / self.MAX_SPEED
        wz_norm = wz / math.pi
        steer_norm = float(self._prev_action[0])

        obs = np.concatenate([
            lidar,
            np.array([body_vx, body_vy, wz_norm, steer_norm], dtype=np.float32),
        ]).astype(np.float32)
        np.nan_to_num(obs, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(obs, -1.0, 1.0)

    def _compute_reward(self, progress_delta, cte, action, off_track, stuck, lap_completed):
        # Pure time-optimal racing reward: maximize progress per step, no centerline penalty
        # so the agent can cut apexes freely, plus a small time cost per step to push pace.
        reward = 3.0 * progress_delta
        reward -= 0.05  # time pressure: finish meters in fewer steps
        reward -= 0.015 * abs(float(action[0] - self._prev_action[0]))
        if lap_completed:
            reward += 15.0
        if off_track:
            reward -= 15.0
        if stuck:
            reward -= 8.0
        return reward

    def _local_track_features(self, pos):
        # search locally around previous waypoint to avoid hairpin teleportation
        offsets = np.arange(-10, 26)
        cand_idx = (self._closest_idx + offsets) % self.n_waypoints
        dists = np.linalg.norm(self.raceline[cand_idx] - pos, axis=1)
        best = int(dists.argmin())
        return int(cand_idx[best]), float(dists[best])
