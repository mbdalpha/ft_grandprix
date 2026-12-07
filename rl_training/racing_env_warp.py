# GPU-batched gymnasium env wrapping ft_grandprix via MuJoCo Warp
#
# runs N parallel physics worlds on one GPU for fast RL training.
# implements the SB3 VecEnv interface so it works with SAC, PPO, etc.
#
# obs/action spaces match racing_env.py:
#   obs (94-dim): [0:90] lidar/MAX_RANGE, [90] fwd vel, [91] lat vel, [92] yaw rate, [93] prev steer
#   action (2-dim, [-1,1]): [0] steering, [1] speed
#
# requires: pip install mujoco mujoco-warp warp-lang stable-baselines3 gymnasium svg.path

import os
import sys
import math
import json
import contextlib
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


@contextlib.contextmanager
def _suppress_stderr():
    # mjwarp heightfield CCD kernels print thousands of harmless overflow warnings
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    old_fd = os.dup(2)
    os.dup2(devnull_fd, 2)
    try:
        yield
    finally:
        os.dup2(old_fd, 2)
        os.close(devnull_fd)
        os.close(old_fd)

try:
    import mujoco.warp as mjwarp
    import warp as wp
    HAS_WARP = True
except ImportError:
    try:
        import mujoco_warp as mjwarp
        import warp as wp
        HAS_WARP = True
    except ImportError:
        HAS_WARP = False

from stable_baselines3.common.vec_env.base_vec_env import VecEnv


def _extract_path(svg_path, points=100):
    import xml.etree.ElementTree as ET
    import re
    import svg.path as svgp

    root = ET.parse(svg_path).getroot()
    ns = re.match(r"\{(.+)\}", root.tag)
    ns = "{" + ns.group(1) + "}" if ns else ""
    d = root.find(f"{ns}g").find(f"{ns}path").attrib["d"]
    p = svgp.parse_path(d)
    m = np.array(
        [[c.real, c.imag] for c in (p.point(i / points) for i in range(points))]
    )
    return m


def _euler_to_quat(yaw, pitch=0.0, roll=0.0):
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def _batch_quaternion_to_yaw(quats):
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    t3 = 2.0 * (w * z + x * y)
    t4 = 1.0 - 2.0 * (y * y + z * z)
    return np.arctan2(t3, t4)


def _batch_angle_wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class FTGrandPrixWarpEnv(VecEnv):

    MAX_RANGE = 20.0
    STEER_MAX = 1.0
    MIN_SPEED = -5.0
    DEFAULT_MAX_SPEED = 20.0
    DEFAULT_ACTION_REPEAT = 5
    MAX_EPISODE_STEPS = 3000  # 60s sim time at 50Hz (3+ laps at <20s)
    OFF_TRACK_DIST = 1.6
    NO_PROGRESS_PATIENCE = 120

    def __init__(
        self,
        project_root,
        n_envs=256,
        max_speed=None,
        action_repeat=None,
        randomise_start=True,
        track="track",
        rendered_dir=None,
    ):
        if not HAS_WARP:
            raise ImportError(
                "MJWarp not available. Install with:\n"
                "  pip install mujoco mujoco-warp warp-lang"
            )

        self.project_root = project_root
        self.max_speed = max_speed if max_speed is not None else self.DEFAULT_MAX_SPEED
        self.action_repeat = (
            action_repeat if action_repeat is not None else self.DEFAULT_ACTION_REPEAT
        )
        self.randomise_start = randomise_start
        self.track = track

        # load mujoco model
        if rendered_dir is not None:
            self._rendered_dir = rendered_dir
            track_name = os.path.basename(rendered_dir.rstrip("/"))
            model_path = os.path.join(rendered_dir, "car_training.xml")
            if not os.path.exists(model_path):
                model_path = os.path.join(rendered_dir, "car.xml")
            meta_path = os.path.join(rendered_dir, "car_training.json")
            if not os.path.exists(meta_path):
                meta_path = os.path.join(rendered_dir, "car.json")

            self.mj_model = mujoco.MjModel.from_xml_path(model_path)
            with open(meta_path) as f:
                mjcf_meta = json.load(f)

            map_meta_path = os.path.join(rendered_dir, "chunks", "metadata.json")
            with open(map_meta_path) as f:
                self.map_meta = json.load(f)

            svg_path = os.path.join(rendered_dir, f"{track_name}-path.svg")
            raw_path = _extract_path(svg_path, points=200)
        else:
            self._rendered_dir = os.path.join(project_root, "rendered")
            model_path = os.path.join(self._rendered_dir, "car_training.xml")
            if not os.path.exists(model_path):
                model_path = os.path.join(self._rendered_dir, "car.xml")
            meta_path = os.path.join(self._rendered_dir, "car.json")

            self.mj_model = mujoco.MjModel.from_xml_path(model_path)
            with open(meta_path) as f:
                mjcf_meta = json.load(f)

            template_dir = os.path.join(project_root, "template")
            map_meta_path = os.path.join(self._rendered_dir, "chunks", "metadata.json")
            with open(map_meta_path) as f:
                self.map_meta = json.load(f)

            svg_path = os.path.join(template_dir, f"{track}-path.svg")
            raw_path = _extract_path(svg_path, points=200)

        self.n_rangefinders = mjcf_meta.get("rangefinders", 90)
        self.nq = self.mj_model.nq
        self.nv = self.mj_model.nv
        self.nu = self.mj_model.nu

        self.fwd_actuator_id = self.mj_model.actuator("forward #0").id
        self.turn_actuator_id = self.mj_model.actuator("turn #0").id

        self.rf_addrs = np.array(
            [
                self.mj_model.sensor_adr[
                    self.mj_model.sensor(f"rangefinder #0.#{j}").id
                ]
                for j in range(self.n_rangefinders)
            ],
            dtype=np.int32,
        )

        car_joint_id = self.mj_model.joint("car #0").id
        self.qpos_adr = self.mj_model.jnt_qposadr[car_joint_id]
        self.qvel_adr = self.mj_model.jnt_dofadr[car_joint_id]

        # raceline
        raw_path[:, 0] = (
            raw_path[:, 0]
            / self.map_meta["width"]
            * self.map_meta["chunk_width"]
            * self.map_meta["scale"]
        )
        raw_path[:, 1] = (
            -raw_path[:, 1]
            / self.map_meta["height"]
            * self.map_meta["chunk_height"]
            * self.map_meta["scale"]
        )
        self.raceline = raw_path.astype(np.float64)
        self.n_waypoints = len(self.raceline)

        diffs = np.diff(self.raceline, axis=0, append=self.raceline[:1])
        self.raceline_headings = np.arctan2(diffs[:, 1], diffs[:, 0])

        seg_lens = np.linalg.norm(diffs, axis=1)
        self.raceline_cum_dist = np.concatenate([[0], np.cumsum(seg_lens)])
        self.track_length = self.raceline_cum_dist[-1]

        # precompute curvature at each waypoint
        heading_diffs = _batch_angle_wrap(
            np.diff(self.raceline_headings, append=self.raceline_headings[0])
        )
        safe_lens = np.maximum(seg_lens, 1e-6)
        raw_curvature = np.abs(heading_diffs) / safe_lens
        kernel_size = 7
        kernel = np.ones(kernel_size) / kernel_size
        self.raceline_curvature = np.convolve(
            np.pad(raw_curvature, kernel_size, mode="wrap"),
            kernel, mode="same",
        )[kernel_size:-kernel_size]

        # init mjwarp on GPU
        self.mjw_model = mjwarp.put_model(self.mj_model)
        if hasattr(self.mjw_model.opt, "warn_overflow"):
            self.mjw_model.opt.warn_overflow = 0
        mj_data = mujoco.MjData(self.mj_model)
        self.mjw_data = mjwarp.put_data(self.mj_model, mj_data, nworld=n_envs)

        self._rng = np.random.default_rng(42)
        self._closest_indices = np.zeros(n_envs, dtype=np.int32)
        self._prev_progress = np.zeros(n_envs, dtype=np.float64)
        self._prev_yaws = np.zeros(n_envs, dtype=np.float64)
        self._prev_actions = np.zeros((n_envs, 2), dtype=np.float32)
        self._step_counts = np.zeros(n_envs, dtype=np.int32)
        self._no_progress_counts = np.zeros(n_envs, dtype=np.int32)
        self._lap_progress_accumulated = np.zeros(n_envs, dtype=np.float64)
        self._lap_start_steps = np.zeros(n_envs, dtype=np.int32)
        self._actions = np.zeros((n_envs, 2), dtype=np.float32)

        self._all_true = wp.array(
            np.ones(n_envs, dtype=bool), dtype=wp.bool, device="cuda:0"
        )

        obs_dim = self.n_rangefinders + 4
        observation_space = spaces.Box(
            -1.0, 1.0, shape=(obs_dim,), dtype=np.float32
        )
        action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        super().__init__(n_envs, observation_space, action_space)

    def _build_start_state(self, indices):
        state = np.zeros((self.num_envs, self.nq + self.nv), dtype=np.float32)
        a = self.qpos_adr
        for i, idx in indices:
            pos = self.raceline[idx]
            heading = self.raceline_headings[idx]
            quat = _euler_to_quat(heading)
            state[i, a + 0] = pos[0]
            state[i, a + 1] = pos[1]
            state[i, a + 2] = 0.04
            state[i, a + 3] = quat[0]
            state[i, a + 4] = quat[1]
            state[i, a + 5] = quat[2]
            state[i, a + 6] = quat[3]
        return state

    def reset(self):
        mjwarp.reset_data(self.mjw_model, self.mjw_data, reset=self._all_true)

        if self.randomise_start:
            wp_indices = self._rng.integers(0, self.n_waypoints, size=self.num_envs)
        else:
            wp_indices = np.full(self.num_envs, 10, dtype=np.int32)

        env_wp_pairs = list(enumerate(wp_indices))
        state = self._build_start_state(env_wp_pairs)
        wp_state = wp.array(state, dtype=wp.float32, device="cuda:0")
        mjwarp.set_state(
            self.mjw_model, self.mjw_data, wp_state,
            mjwarp.State.QPOS | mjwarp.State.QVEL,
            active=self._all_true,
        )
        with _suppress_stderr():
            mjwarp.forward(self.mjw_model, self.mjw_data)

        self._closest_indices = wp_indices.astype(np.int32)
        self._prev_progress = self.raceline_cum_dist[wp_indices].copy()
        self._prev_yaws = self.raceline_headings[wp_indices].copy()
        self._prev_actions[:] = 0.0
        self._step_counts[:] = 0
        self._no_progress_counts[:] = 0
        self._lap_progress_accumulated[:] = 0.0
        self._lap_start_steps[:] = 0

        return self._compute_obs(wz_override=np.zeros(self.num_envs, dtype=np.float64))

    def step_async(self, actions):
        self._actions = np.clip(actions, -1.0, 1.0).astype(np.float32)

    def step_wait(self):
        actions = self._actions

        steering = actions[:, 0] * self.STEER_MAX
        speed = self.MIN_SPEED + (actions[:, 1] + 1.0) / 2.0 * (self.max_speed - self.MIN_SPEED)

        ctrl = np.zeros((self.num_envs, self.nu), dtype=np.float32)
        ctrl[:, self.fwd_actuator_id] = speed
        ctrl[:, self.turn_actuator_id] = steering

        self._write_ctrl(ctrl)
        with _suppress_stderr():
            for _ in range(self.action_repeat):
                mjwarp.step(self.mjw_model, self.mjw_data)

        self._step_counts += 1

        qpos = self.mjw_data.qpos.numpy()
        qvel = self.mjw_data.qvel.numpy()
        sensordata = self.mjw_data.sensordata.numpy()

        a = self.qpos_adr
        positions = qpos[:, a : a + 2]
        quats = qpos[:, a + 3 : a + 7]

        va = self.qvel_adr
        vel_world = qvel[:, va : va + 2]

        yaws = _batch_quaternion_to_yaw(quats)
        dt = self.action_repeat * float(self.mj_model.opt.timestep)
        wz = _batch_angle_wrap(yaws - self._prev_yaws) / dt
        self._prev_yaws = yaws.copy()

        cos_y = np.cos(yaws)
        sin_y = np.sin(yaws)
        body_vx = cos_y * vel_world[:, 0] + sin_y * vel_world[:, 1]
        body_vy = -sin_y * vel_world[:, 0] + cos_y * vel_world[:, 1]

        closest_idx, cte = self._batch_local_track_features(positions)
        progress = self.raceline_cum_dist[closest_idx]
        progress_delta = progress - self._prev_progress

        # wraparound
        wrap_fwd = progress_delta < -self.track_length / 2
        wrap_bwd = progress_delta > self.track_length / 2
        progress_delta[wrap_fwd] += self.track_length
        progress_delta[wrap_bwd] -= self.track_length

        fwd_mask = progress_delta > 0
        self._lap_progress_accumulated[fwd_mask] += progress_delta[fwd_mask]

        # lap completion bonus
        self._lap_bonus = np.zeros(self.num_envs, dtype=np.float64)
        lap_done = (wrap_fwd) & (self._lap_progress_accumulated > self.track_length * 0.8)
        if lap_done.any():
            lap_steps = self._step_counts[lap_done] - self._lap_start_steps[lap_done]
            lap_times = lap_steps * dt
            # huge reward for shaving seconds below 22s (sub-20s gets +54+ per lap!)
            self._lap_bonus[lap_done] = 30.0 + 120.0 * np.maximum(0.0, (22.0 - lap_times) / 10.0)
            self._lap_start_steps[lap_done] = self._step_counts[lap_done]
            self._lap_progress_accumulated[lap_done] = 0.0

        # termination
        off_track = cte > self.OFF_TRACK_DIST

        nan_state = np.isnan(positions).any(axis=1) | np.isnan(vel_world).any(axis=1)
        off_track = off_track | nan_state

        no_progress = progress_delta <= 0.005
        self._no_progress_counts[no_progress] += 1
        self._no_progress_counts[~no_progress] = 0
        stuck = self._no_progress_counts > self.NO_PROGRESS_PATIENCE

        timeout = self._step_counts >= self.MAX_EPISODE_STEPS

        terminated = off_track | stuck
        truncated = timeout
        dones = terminated | truncated

        # sanitise NaN before reward
        if nan_state.any():
            progress_delta = np.where(nan_state, 0.0, progress_delta)
            body_vx = np.where(nan_state, 0.0, body_vx)
            body_vy = np.where(nan_state, 0.0, body_vy)
            cte = np.where(nan_state, self.OFF_TRACK_DIST, cte)
            wz = np.where(nan_state, 0.0, wz)

        rewards = self._compute_rewards(
            progress_delta, body_vx, cte, actions, off_track, stuck,
        )
        rewards += self._lap_bonus

        obs = self._build_obs(sensordata, body_vx, body_vy, wz, actions[:, 0])

        self._closest_indices = np.where(nan_state, self._closest_indices, closest_idx)
        clean_progress = np.where(nan_state, self._prev_progress, progress)
        self._prev_progress = clean_progress.copy()
        self._prev_actions = actions.copy()

        # auto-reset done envs
        infos = [{} for _ in range(self.num_envs)]
        done_indices = np.where(dones)[0]

        if len(done_indices) > 0:
            for i in done_indices:
                infos[i]["terminal_observation"] = obs[i].copy()
                infos[i]["TimeLimit.truncated"] = (
                    bool(truncated[i]) and not bool(terminated[i])
                )

            reset_mask = np.zeros(self.num_envs, dtype=bool)
            reset_mask[done_indices] = True
            wp_mask = wp.array(reset_mask, dtype=wp.bool, device="cuda:0")

            mjwarp.reset_data(self.mjw_model, self.mjw_data, reset=wp_mask)

            if self.randomise_start:
                wp_indices = self._rng.integers(0, self.n_waypoints, size=len(done_indices))
            else:
                wp_indices = np.full(len(done_indices), 10, dtype=np.int32)

            env_wp_pairs = list(zip(done_indices, wp_indices))
            state = self._build_start_state(env_wp_pairs)
            wp_state = wp.array(state, dtype=wp.float32, device="cuda:0")
            mjwarp.set_state(
                self.mjw_model, self.mjw_data, wp_state,
                mjwarp.State.QPOS | mjwarp.State.QVEL,
                active=wp_mask,
            )
            with _suppress_stderr():
                mjwarp.forward(self.mjw_model, self.mjw_data)

            # reset per-env tracking state BEFORE building reset obs
            for j, i in enumerate(done_indices):
                idx = int(wp_indices[j])
                self._closest_indices[i] = idx
                self._prev_progress[i] = self.raceline_cum_dist[idx]
                self._prev_yaws[i] = self.raceline_headings[idx]
                self._prev_actions[i] = 0.0
                self._step_counts[i] = 0
                self._no_progress_counts[i] = 0
                self._lap_progress_accumulated[i] = 0.0
                self._lap_start_steps[i] = 0

            new_obs = self._compute_obs(wz_override=np.zeros(self.num_envs, dtype=np.float64))
            obs[done_indices] = new_obs[done_indices]

        return (
            obs,
            rewards.astype(np.float32),
            dones.astype(np.bool_),
            infos,
        )

    def close(self):
        pass

    def seed(self, seed=None):
        self._rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def render(self, mode="human"):
        pass

    def get_attr(self, attr_name, indices=None):
        if indices is None:
            return [getattr(self, attr_name)] * self.num_envs
        return [getattr(self, attr_name) for _ in indices]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        fn = getattr(self, method_name, None)
        n = len(indices) if indices else self.num_envs
        if fn is not None and callable(fn):
            result = fn(*method_args, **method_kwargs)
            return [result] * n
        return [None] * n

    def env_is_wrapped(self, wrapper_class, indices=None):
        n = len(indices) if indices else self.num_envs
        return [False] * n

    def _write_ctrl(self, ctrl_np):
        src = wp.array(ctrl_np.astype(np.float32), dtype=wp.float32, device="cuda:0")
        wp.copy(self.mjw_data.ctrl, src)

    def _compute_obs(self, wz_override=None):
        sensordata = self.mjw_data.sensordata.numpy()
        qpos = self.mjw_data.qpos.numpy()
        qvel = self.mjw_data.qvel.numpy()

        a = self.qpos_adr
        quats = qpos[:, a + 3 : a + 7]
        yaws = _batch_quaternion_to_yaw(quats)

        va = self.qvel_adr
        vel_world = qvel[:, va : va + 2]
        wz = wz_override if wz_override is not None else np.zeros(self.num_envs, dtype=np.float64)

        cos_y = np.cos(yaws)
        sin_y = np.sin(yaws)
        body_vx = cos_y * vel_world[:, 0] + sin_y * vel_world[:, 1]
        body_vy = -sin_y * vel_world[:, 0] + cos_y * vel_world[:, 1]

        return self._build_obs(sensordata, body_vx, body_vy, wz, self._prev_actions[:, 0])

    def _build_obs(self, sensordata, body_vx, body_vy, wz, steer_norm):
        lidar = sensordata[:, self.rf_addrs]
        lidar = np.where(lidar < 0, self.MAX_RANGE, lidar)
        lidar = np.clip(lidar, 0.0, self.MAX_RANGE) / self.MAX_RANGE

        obs = np.concatenate(
            [
                lidar,
                (body_vx / self.max_speed)[:, None],
                (body_vy / self.max_speed)[:, None],
                (wz / np.pi)[:, None],
                steer_norm[:, None],
            ],
            axis=1,
        ).astype(np.float32)

        np.nan_to_num(obs, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(obs, -1.0, 1.0)

    def _compute_rewards(self, progress_delta, body_vx, cte, actions, off_track, stuck):
        # 50Hz time-optimal reward with active braking & steep crash penalty
        spd = np.maximum(body_vx, 0.0)
        rewards = 3.0 * progress_delta * (1.0 + 0.3 * spd)
        rewards -= 0.10
        steer_delta = np.abs(actions[:, 0] - self._prev_actions[:, 0])
        rewards -= 0.01 * steer_delta
        rewards[off_track] -= 50.0
        rewards[stuck] -= 20.0
        return rewards

    def _batch_local_track_features(self, positions):
        offsets = np.arange(-10, 26, dtype=np.int32)[None, :]
        cand_idx = (self._closest_indices[:, None] + offsets) % self.n_waypoints
        cand_pos = self.raceline[cand_idx]  # (n_envs, W, 2)
        dists = np.linalg.norm(positions[:, None, :] - cand_pos, axis=2)
        best = dists.argmin(axis=1)
        row_idx = np.arange(self.num_envs)
        return cand_idx[row_idx, best], dists[row_idx, best]
