# GPU-batched 4-car racing env via MuJoCo Warp
#
# Car #0 is the RL agent (exact same 94-dim obs & 2-dim action as racing_env_warp.py,
# so solo-trained checkpoints warm-start seamlessly).
# Cars #1..#3 are vectorized pure-pursuit opponent bots staggered ahead of Car #0.
#
# Supports two reward modes:
#   mode="clean"  -> fast racing + heavy car-proximity/contact & self-flip penalties
#   mode="battle" -> fast racing + huge bonuses for flipping/knocking out opponent cars
#                    while staying upright itself!

import os
import math
import json
import numpy as np
from gymnasium import spaces
import mujoco

from rl_training.racing_env_warp import (
    HAS_WARP,
    _suppress_stderr,
    _extract_path,
    _euler_to_quat,
    _batch_quaternion_to_yaw,
    _batch_angle_wrap,
)

if HAS_WARP:
    try:
        import mujoco.warp as mjwarp
    except ImportError:
        import mujoco_warp as mjwarp
    import warp as wp

from stable_baselines3.common.vec_env.base_vec_env import VecEnv


def _batch_up_z(quats):
    # z-component of body up vector (0,0,1) rotated by quaternion (w,x,y,z)
    # 1.0 = flat upright, 0.0 = 90 deg on side, -1.0 = upside down
    x, y = quats[:, 1], quats[:, 2]
    return 1.0 - 2.0 * (x * x + y * y)


class FTGrandPrixMultiCarWarpEnv(VecEnv):

    MAX_RANGE = 10.0
    STEER_MAX = 0.8
    MIN_SPEED = 0.0
    DEFAULT_MAX_SPEED = 20.0
    DEFAULT_ACTION_REPEAT = 10
    MAX_EPISODE_STEPS = 1200  # 48s sim time at 25Hz (2+ laps in traffic)
    OFF_TRACK_DIST = 1.6
    NO_PROGRESS_PATIENCE = 75
    N_CARS = 4

    def __init__(
        self,
        rendered_dir,
        n_envs=128,
        mode="clean",
        max_speed=None,
        action_repeat=None,
        randomise_start=True,
    ):
        if not HAS_WARP:
            raise ImportError("MJWarp not available")
        assert mode in ("clean", "battle"), f"Unknown mode: {mode}"

        self.mode = mode
        self.max_speed = max_speed if max_speed is not None else self.DEFAULT_MAX_SPEED
        self.action_repeat = (
            action_repeat if action_repeat is not None else self.DEFAULT_ACTION_REPEAT
        )
        self.randomise_start = randomise_start

        model_path = os.path.join(rendered_dir, "car_training.xml")
        if not os.path.exists(model_path):
            model_path = os.path.join(rendered_dir, "car.xml")
        meta_path = os.path.join(rendered_dir, "car_training.json")
        if not os.path.exists(meta_path):
            meta_path = os.path.join(rendered_dir, "car.json")

        self.mj_model = mujoco.MjModel.from_xml_path(model_path)
        with open(meta_path) as f:
            mjcf_meta = json.load(f)
        with open(os.path.join(rendered_dir, "chunks", "metadata.json")) as f:
            self.map_meta = json.load(f)

        svg_path = os.path.join(rendered_dir, "track-path.svg")
        raw_path = _extract_path(svg_path, points=200)
        raw_path[:, 0] = (
            raw_path[:, 0] / self.map_meta["width"]
            * self.map_meta["chunk_width"] * self.map_meta["scale"]
        )
        raw_path[:, 1] = (
            -raw_path[:, 1] / self.map_meta["height"]
            * self.map_meta["chunk_height"] * self.map_meta["scale"]
        )
        self.raceline = raw_path.astype(np.float64)
        self.n_waypoints = len(self.raceline)

        diffs = np.diff(self.raceline, axis=0, append=self.raceline[:1])
        self.raceline_headings = np.arctan2(diffs[:, 1], diffs[:, 0])
        # unit left-normal for slight lateral staggering on spawn
        norms = np.maximum(np.linalg.norm(diffs, axis=1, keepdims=True), 1e-6)
        tangents = diffs / norms
        self.raceline_normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

        seg_lens = np.linalg.norm(diffs, axis=1)
        self.raceline_cum_dist = np.concatenate([[0.0], np.cumsum(seg_lens)])
        self.track_length = float(self.raceline_cum_dist[-1])

        self.n_rangefinders = mjcf_meta.get("rangefinders", 90)
        self.nq = self.mj_model.nq
        self.nv = self.mj_model.nv
        self.nu = self.mj_model.nu

        self.fwd_ids = [self.mj_model.actuator(f"forward #{c}").id for c in range(self.N_CARS)]
        self.turn_ids = [self.mj_model.actuator(f"turn #{c}").id for c in range(self.N_CARS)]
        self.qpos_adrs = [self.mj_model.jnt_qposadr[self.mj_model.joint(f"car #{c}").id] for c in range(self.N_CARS)]
        self.qvel_adrs = [self.mj_model.jnt_dofadr[self.mj_model.joint(f"car #{c}").id] for c in range(self.N_CARS)]

        # Only Car #0's rangefinders are needed for the RL policy!
        self.rf_addrs = np.array(
            [
                self.mj_model.sensor_adr[self.mj_model.sensor(f"rangefinder #0.#{j}").id]
                for j in range(self.n_rangefinders)
            ],
            dtype=np.int32,
        )

        # Init MJWarp on GPU
        self.mjw_model = mjwarp.put_model(self.mj_model)
        if hasattr(self.mjw_model.opt, "warn_overflow"):
            self.mjw_model.opt.warn_overflow = 0
        mj_data = mujoco.MjData(self.mj_model)
        self.mjw_data = mjwarp.put_data(self.mj_model, mj_data, nworld=n_envs)

        self._rng = np.random.default_rng(42)
        self._closest_indices = np.zeros((n_envs, self.N_CARS), dtype=np.int32)
        self._prev_progress = np.zeros(n_envs, dtype=np.float64)
        self._prev_yaws = np.zeros(n_envs, dtype=np.float64)
        self._prev_actions = np.zeros((n_envs, 2), dtype=np.float32)
        self._step_counts = np.zeros(n_envs, dtype=np.int32)
        self._no_progress_counts = np.zeros(n_envs, dtype=np.int32)
        self._lap_progress_accumulated = np.zeros(n_envs, dtype=np.float64)
        self._lap_start_steps = np.zeros(n_envs, dtype=np.int32)
        self._actions = np.zeros((n_envs, 2), dtype=np.float32)

        # Per-opponent status (3 opponents per env)
        self._opp_speeds = np.zeros((n_envs, self.N_CARS - 1), dtype=np.float32)
        self._opp_flipped = np.zeros((n_envs, self.N_CARS - 1), dtype=bool)
        self._opp_knocked = np.zeros((n_envs, self.N_CARS - 1), dtype=bool)
        self._total_opp_flips = 0
        self._total_self_flips = 0
        self._total_contacts = 0

        self._all_true = wp.array(
            np.ones(n_envs, dtype=bool), dtype=wp.bool, device="cuda:0"
        )

        obs_dim = self.n_rangefinders + 4
        observation_space = spaces.Box(-1.0, 1.0, shape=(obs_dim,), dtype=np.float32)
        action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        super().__init__(n_envs, observation_space, action_space)

    def _build_start_state(self, env_indices, wp0_list):
        state = np.zeros((self.num_envs, self.nq + self.nv), dtype=np.float32)
        # Stagger opponents ahead of Car #0 so Car #0 immediately enters traffic!
        staggers = [0, 5, 12, 21]
        lat_offsets = [0.0, -0.25, 0.25, 0.0]
        for idx_pos, env_i in enumerate(env_indices):
            wp0 = int(wp0_list[idx_pos])
            for c in range(self.N_CARS):
                wp_c = (wp0 + staggers[c]) % self.n_waypoints
                pos = self.raceline[wp_c] + lat_offsets[c] * self.raceline_normals[wp_c]
                hdg = float(self.raceline_headings[wp_c])
                quat = _euler_to_quat(hdg)
                a = self.qpos_adrs[c]
                state[env_i, a + 0] = pos[0]
                state[env_i, a + 1] = pos[1]
                state[env_i, a + 2] = 0.04
                state[env_i, a + 3] = quat[0]
                state[env_i, a + 4] = quat[1]
                state[env_i, a + 5] = quat[2]
                state[env_i, a + 6] = quat[3]
                self._closest_indices[env_i, c] = wp_c
        return state

    def _randomize_opp_speeds(self, env_indices):
        # Mix of slow/medium/fast bots (ctrl 3.5..7.5 -> ~1.8..3.6 m/s)
        self._opp_speeds[env_indices] = self._rng.uniform(
            3.5, 7.5, size=(len(env_indices), self.N_CARS - 1)
        ).astype(np.float32)

    def reset(self):
        mjwarp.reset_data(self.mjw_model, self.mjw_data, reset=self._all_true)
        if self.randomise_start:
            wp0 = self._rng.integers(0, self.n_waypoints, size=self.num_envs)
        else:
            wp0 = np.full(self.num_envs, 10, dtype=np.int32)

        all_envs = np.arange(self.num_envs)
        state = self._build_start_state(all_envs, wp0)
        wp_state = wp.array(state, dtype=wp.float32, device="cuda:0")
        mjwarp.set_state(
            self.mjw_model, self.mjw_data, wp_state,
            mjwarp.State.QPOS | mjwarp.State.QVEL,
            active=self._all_true,
        )
        with _suppress_stderr():
            mjwarp.forward(self.mjw_model, self.mjw_data)

        self._randomize_opp_speeds(all_envs)
        self._prev_progress = self.raceline_cum_dist[wp0].copy()
        self._prev_yaws = self.raceline_headings[wp0].copy()
        self._prev_actions[:] = 0.0
        self._step_counts[:] = 0
        self._no_progress_counts[:] = 0
        self._lap_progress_accumulated[:] = 0.0
        self._lap_start_steps[:] = 0
        self._opp_flipped[:] = False
        self._opp_knocked[:] = False

        return self._compute_obs(wz_override=np.zeros(self.num_envs, dtype=np.float64))

    def step_async(self, actions):
        self._actions = np.clip(actions, -1.0, 1.0).astype(np.float32)

    def _compute_opponent_ctrls(self, qpos, ctrl):
        # Pure-pursuit vectorized controller for Cars #1..#3
        for c in range(1, self.N_CARS):
            a = self.qpos_adrs[c]
            pos = qpos[:, a : a + 2]
            quats = qpos[:, a + 3 : a + 7]
            yaws = _batch_quaternion_to_yaw(quats)
            up_z = _batch_up_z(quats)

            # Local closest waypoint
            offsets = np.arange(-8, 20, dtype=np.int32)[None, :]
            cand = (self._closest_indices[:, c : c + 1] + offsets) % self.n_waypoints
            cand_pos = self.raceline[cand]
            dists = np.linalg.norm(pos[:, None, :] - cand_pos, axis=2)
            best = dists.argmin(axis=1)
            row_idx = np.arange(self.num_envs)
            closest = cand[row_idx, best]
            self._closest_indices[:, c] = closest

            # Aim 4 waypoints ahead
            target_idx = (closest + 4) % self.n_waypoints
            target_pos = self.raceline[target_idx]
            desired_hdg = np.arctan2(target_pos[:, 1] - pos[:, 1], target_pos[:, 0] - pos[:, 0])
            hdg_err = _batch_angle_wrap(desired_hdg - yaws)
            steer = np.clip(1.6 * hdg_err, -0.7, 0.7)

            # Slow down in sharper turns; stop if flipped
            alive = (up_z > 0.55) & (~self._opp_flipped[:, c - 1])
            spd = np.where(alive, self._opp_speeds[:, c - 1] * np.clip(1.0 - 0.5 * np.abs(hdg_err), 0.35, 1.0), 0.0)
            ctrl[:, self.fwd_ids[c]] = spd
            ctrl[:, self.turn_ids[c]] = np.where(alive, steer, 0.0)

    def step_wait(self):
        actions = self._actions
        qpos_pre = self.mjw_data.qpos.numpy()

        ctrl = np.zeros((self.num_envs, self.nu), dtype=np.float32)
        ctrl[:, self.turn_ids[0]] = actions[:, 0] * self.STEER_MAX
        ctrl[:, self.fwd_ids[0]] = self.MIN_SPEED + (actions[:, 1] + 1.0) / 2.0 * (self.max_speed - self.MIN_SPEED)
        self._compute_opponent_ctrls(qpos_pre, ctrl)

        src = wp.array(ctrl, dtype=wp.float32, device="cuda:0")
        wp.copy(self.mjw_data.ctrl, src)

        with _suppress_stderr():
            for _ in range(self.action_repeat):
                mjwarp.step(self.mjw_model, self.mjw_data)

        self._step_counts += 1

        qpos = self.mjw_data.qpos.numpy()
        qvel = self.mjw_data.qvel.numpy()
        sensordata = self.mjw_data.sensordata.numpy()

        # Car #0 kinematics
        a0 = self.qpos_adrs[0]
        va0 = self.qvel_adrs[0]
        pos0 = qpos[:, a0 : a0 + 2]
        quats0 = qpos[:, a0 + 3 : a0 + 7]
        vel0 = qvel[:, va0 : va0 + 2]
        yaws0 = _batch_quaternion_to_yaw(quats0)
        up_z0 = _batch_up_z(quats0)

        dt = self.action_repeat * float(self.mj_model.opt.timestep)
        wz0 = _batch_angle_wrap(yaws0 - self._prev_yaws) / dt
        self._prev_yaws = yaws0.copy()

        cos_y, sin_y = np.cos(yaws0), np.sin(yaws0)
        body_vx = cos_y * vel0[:, 0] + sin_y * vel0[:, 1]
        body_vy = -sin_y * vel0[:, 0] + cos_y * vel0[:, 1]

        # Car #0 local track progress
        offsets = np.arange(-10, 26, dtype=np.int32)[None, :]
        cand = (self._closest_indices[:, 0:1] + offsets) % self.n_waypoints
        dists = np.linalg.norm(pos0[:, None, :] - self.raceline[cand], axis=2)
        best = dists.argmin(axis=1)
        row_idx = np.arange(self.num_envs)
        closest0 = cand[row_idx, best]
        cte0 = dists[row_idx, best]
        progress = self.raceline_cum_dist[closest0]
        progress_delta = progress - self._prev_progress

        wrap_fwd = progress_delta < -self.track_length / 2.0
        wrap_bwd = progress_delta > self.track_length / 2.0
        progress_delta[wrap_fwd] += self.track_length
        progress_delta[wrap_bwd] -= self.track_length

        fwd_mask = progress_delta > 0.0
        self._lap_progress_accumulated[fwd_mask] += progress_delta[fwd_mask]

        lap_bonus = np.zeros(self.num_envs, dtype=np.float64)
        lap_done = wrap_fwd & (self._lap_progress_accumulated > self.track_length * 0.8)
        if lap_done.any():
            lap_steps = self._step_counts[lap_done] - self._lap_start_steps[lap_done]
            lap_times = lap_steps * dt
            lap_bonus[lap_done] = 30.0 + 80.0 * np.maximum(0.0, (24.0 - lap_times) / 10.0)
            self._lap_start_steps[lap_done] = self._step_counts[lap_done]
            self._lap_progress_accumulated[lap_done] = 0.0

        # Opponent distances & flip/knockout detection
        min_opp_dist = np.full(self.num_envs, 99.0, dtype=np.float64)
        newly_flipped = np.zeros(self.num_envs, dtype=np.int32)
        newly_knocked = np.zeros(self.num_envs, dtype=np.int32)
        for c in range(1, self.N_CARS):
            ac = self.qpos_adrs[c]
            posc = qpos[:, ac : ac + 2]
            quatsc = qpos[:, ac + 3 : ac + 7]
            up_zc = _batch_up_z(quatsc)
            d_0c = np.linalg.norm(pos0 - posc, axis=1)
            min_opp_dist = np.minimum(min_opp_dist, d_0c)

            # Opponent flip detection (only credited to Car #0 when it is right there)
            is_flipped = up_zc < 0.55
            new_flip = is_flipped & (~self._opp_flipped[:, c - 1])
            self._opp_flipped[:, c - 1] |= is_flipped
            newly_flipped += (new_flip & (d_0c < 1.5)).astype(np.int32)

            # Opponent knocked far off track while Car #0 is nearby (< 2.5m)
            opp_cte = np.linalg.norm(posc - self.raceline[self._closest_indices[:, c]], axis=1)
            is_knocked = (opp_cte > 1.8) & (d_0c < 2.5)
            new_knock = is_knocked & (~self._opp_knocked[:, c - 1])
            self._opp_knocked[:, c - 1] |= is_knocked
            newly_knocked += new_knock.astype(np.int32)

        nan_state = np.isnan(pos0).any(axis=1) | np.isnan(vel0).any(axis=1)
        self_flipped = (up_z0 < 0.50) & (~nan_state)
        off_track = (cte0 > self.OFF_TRACK_DIST) | nan_state

        no_progress = progress_delta <= 0.005
        self._no_progress_counts[no_progress] += 1
        self._no_progress_counts[~no_progress] = 0
        stuck = self._no_progress_counts > self.NO_PROGRESS_PATIENCE
        timeout = self._step_counts >= self.MAX_EPISODE_STEPS

        terminated = off_track | stuck | self_flipped
        truncated = timeout
        dones = terminated | truncated

        if nan_state.any():
            progress_delta = np.where(nan_state, 0.0, progress_delta)
            body_vx = np.where(nan_state, 0.0, body_vx)
            body_vy = np.where(nan_state, 0.0, body_vy)
            wz0 = np.where(nan_state, 0.0, wz0)

        self._total_opp_flips += int(newly_flipped.sum())
        self._total_self_flips += int(self_flipped.sum())
        self._total_contacts += int((min_opp_dist < 0.28).sum())

        # Compute mode-specific rewards
        spd = np.maximum(body_vx, 0.0)
        rewards = 2.5 * progress_delta * (1.0 + 0.4 * spd) - 0.15
        steer_delta = np.abs(actions[:, 0] - self._prev_actions[:, 0])
        rewards -= 0.015 * steer_delta
        rewards += lap_bonus

        if self.mode == "clean":
            # Heavy proximity + contact + self-flip penalties for clean passing
            rewards -= np.where(min_opp_dist < 0.45, 3.0, 0.0)
            rewards -= np.where(min_opp_dist < 0.28, 15.0, 0.0)
            rewards[self_flipped] -= 60.0
        else:
            # BATTLE MODE: fast racing + massive takedown bonuses for flipping opponents!
            upright = (up_z0 > 0.70) & (~self_flipped)
            rewards += np.where(upright, 120.0 * newly_flipped, 0.0)
            rewards += np.where(upright, 25.0 * newly_knocked, 0.0)
            # Encourage aggressive high-speed contact while staying upright
            close_ram = upright & (min_opp_dist < 0.30) & (body_vx > 1.8)
            rewards += np.where(close_ram, 2.5, 0.0)
            rewards[self_flipped] -= 80.0

        rewards[off_track] -= 50.0
        rewards[stuck] -= 20.0

        obs = self._build_obs(sensordata, body_vx, body_vy, wz0, actions[:, 0])

        self._closest_indices[:, 0] = np.where(nan_state, self._closest_indices[:, 0], closest0)
        self._prev_progress = np.where(nan_state, self._prev_progress, progress).copy()
        self._prev_actions = actions.copy()

        infos = [{} for _ in range(self.num_envs)]
        done_indices = np.where(dones)[0]

        if len(done_indices) > 0:
            for i in done_indices:
                infos[i]["terminal_observation"] = obs[i].copy()
                infos[i]["TimeLimit.truncated"] = bool(truncated[i]) and not bool(terminated[i])

            reset_mask = np.zeros(self.num_envs, dtype=bool)
            reset_mask[done_indices] = True
            wp_mask = wp.array(reset_mask, dtype=wp.bool, device="cuda:0")
            mjwarp.reset_data(self.mjw_model, self.mjw_data, reset=wp_mask)

            if self.randomise_start:
                wp0 = self._rng.integers(0, self.n_waypoints, size=len(done_indices))
            else:
                wp0 = np.full(len(done_indices), 10, dtype=np.int32)

            state = self._build_start_state(done_indices, wp0)
            wp_state = wp.array(state, dtype=wp.float32, device="cuda:0")
            mjwarp.set_state(
                self.mjw_model, self.mjw_data, wp_state,
                mjwarp.State.QPOS | mjwarp.State.QVEL,
                active=wp_mask,
            )
            with _suppress_stderr():
                mjwarp.forward(self.mjw_model, self.mjw_data)

            self._randomize_opp_speeds(done_indices)
            for j, i in enumerate(done_indices):
                idx = int(wp0[j])
                self._prev_progress[i] = self.raceline_cum_dist[idx]
                self._prev_yaws[i] = self.raceline_headings[idx]
                self._prev_actions[i] = 0.0
                self._step_counts[i] = 0
                self._no_progress_counts[i] = 0
                self._lap_progress_accumulated[i] = 0.0
                self._lap_start_steps[i] = 0
                self._opp_flipped[i] = False
                self._opp_knocked[i] = False

            new_obs = self._compute_obs(wz_override=np.zeros(self.num_envs, dtype=np.float64))
            obs[done_indices] = new_obs[done_indices]

        return obs, rewards.astype(np.float32), dones.astype(np.bool_), infos

    def _compute_obs(self, wz_override=None):
        sensordata = self.mjw_data.sensordata.numpy()
        qpos = self.mjw_data.qpos.numpy()
        qvel = self.mjw_data.qvel.numpy()

        a0 = self.qpos_adrs[0]
        va0 = self.qvel_adrs[0]
        yaws = _batch_quaternion_to_yaw(qpos[:, a0 + 3 : a0 + 7])
        vel = qvel[:, va0 : va0 + 2]
        wz = wz_override if wz_override is not None else np.zeros(self.num_envs, dtype=np.float64)

        cos_y, sin_y = np.cos(yaws), np.sin(yaws)
        body_vx = cos_y * vel[:, 0] + sin_y * vel[:, 1]
        body_vy = -sin_y * vel[:, 0] + cos_y * vel[:, 1]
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

    def close(self): pass
    def seed(self, seed=None):
        self._rng = np.random.default_rng(seed)
        return [seed] * self.num_envs
    def render(self, mode="human"): pass
    def get_attr(self, attr_name, indices=None):
        n = len(indices) if indices else self.num_envs
        return [getattr(self, attr_name)] * n
    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)
    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        fn = getattr(self, method_name, None)
        n = len(indices) if indices else self.num_envs
        return [fn(*method_args, **method_kwargs)] * n if callable(fn) else [None] * n
    def env_is_wrapped(self, wrapper_class, indices=None):
        n = len(indices) if indices else self.num_envs
        return [False] * n
