#!/usr/bin/env python3
# Headless 4-car race on CPU MuJoCo with the simulator's driver API.
#
#   python -m rl_training.race4 \
#       --car "RL clean=rl:best_model_clean/weights.npz" \
#       --car "reactive=drivers/rr_reactive.py" ...
#
# A car spec is "label=driver.py" or "label=rl:weights.npz[:noshield]".
# Cars are listed back of the grid first. Writes a JSON summary and a
# trajectory file for replays.

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile

import mujoco
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from rl_training.racing_env_warp import _extract_path, _euler_to_quat


class Snapshot:
    def __init__(self, laps, velocity, yaw, pitch, roll, lap_completion, absolute_completion, time):
        self.laps = laps
        self.velocity = velocity
        self.yaw = yaw
        self.pitch = pitch
        self.roll = roll
        self.lap_completion = lap_completion
        self.absolute_completion = absolute_completion
        self.time = time


def quaternion_to_euler(w, x, y, z):
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return yaw, pitch, roll


_tmpdirs = []


def load_driver(spec, idx):
    if spec.startswith("rl:"):
        parts = spec[3:].split(":")
        weights = os.path.join(PROJECT_ROOT, parts[0])
        shield = "noshield" not in parts[1:]
        tmp = tempfile.mkdtemp(prefix="race4_rl_")
        _tmpdirs.append(tmp)
        shutil.copy(os.path.join(PROJECT_ROOT, "drivers", "rl_driver.py"), tmp)
        shutil.copy(weights, os.path.join(tmp, "rl_weights.npz"))
        path = os.path.join(tmp, "rl_driver.py")
        kwargs = {"use_ttc_shield": shield}
    else:
        path = os.path.join(PROJECT_ROOT, spec)
        kwargs = {}
    mod_spec = importlib.util.spec_from_file_location(f"race4_driver_{idx}", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod.Driver(**kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--car", action="append", required=True)
    ap.add_argument("--track", default="rendered_tracks/track_4car")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--start-wp", type=int, default=10)
    ap.add_argument("--out", default="race4_result")
    ap.add_argument("--record-every", type=int, default=10)
    args = ap.parse_args()

    track = os.path.join(PROJECT_ROOT, args.track)
    m = mujoco.MjModel.from_xml_path(os.path.join(track, "car.xml"))
    d = mujoco.MjData(m)
    with open(os.path.join(track, "chunks", "metadata.json")) as f:
        meta = json.load(f)

    line = _extract_path(os.path.join(track, "track-path.svg"), points=200)
    line[:, 0] = line[:, 0] / meta["width"] * meta["chunk_width"] * meta["scale"]
    line[:, 1] = -line[:, 1] / meta["height"] * meta["chunk_height"] * meta["scale"]
    diffs = np.diff(line, axis=0, append=line[:1])
    headings = np.arctan2(diffs[:, 1], diffs[:, 0])
    tangents = diffs / np.maximum(np.linalg.norm(diffs, axis=1, keepdims=True), 1e-6)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    track_len = float(cum[-1])
    n_wp = len(line)

    n = len(args.car)
    assert n <= 4, "the 4-car track has 4 cars"
    labels, drivers = [], []
    for i, c in enumerate(args.car):
        label, spec = c.split("=", 1)
        labels.append(label)
        drivers.append(load_driver(spec, i))

    n_rays = sum(1 for j in range(m.nsensor) if m.sensor(j).name.startswith("rangefinder #0."))
    sensors = [[m.sensor_adr[m.sensor(f"rangefinder #{c}.#{j}").id] for j in range(n_rays)] for c in range(4)]
    fwd = [m.actuator(f"forward #{c}").id for c in range(4)]
    turn = [m.actuator(f"turn #{c}").id for c in range(4)]
    qa = [m.jnt_qposadr[m.joint(f"car #{c}").id] for c in range(4)]
    va = [m.jnt_dofadr[m.joint(f"car #{c}").id] for c in range(4)]
    car_root = [m.body(m.jnt_bodyid[m.joint(f"car #{c}").id]).id for c in range(4)]
    body_car = {}
    for b in range(m.nbody):
        root = m.body_rootid[b]
        for c in range(4):
            if root == car_root[c]:
                body_car[b] = c

    # Grid: car 0 at the back, the rest staggered ahead, alternating sides.
    staggers = [0, 5, 10, 15]
    lat = [0.0, -0.22, 0.22, 0.0]
    mujoco.mj_resetData(m, d)
    closest = np.zeros(4, dtype=int)
    for c in range(4):
        if c < n:
            wp = (args.start_wp + staggers[c]) % n_wp
            pos = line[wp] + lat[c] * normals[wp]
        else:  # park unused cars far away
            wp = 0
            pos = np.array([500.0 + 5 * c, 500.0])
        q = _euler_to_quat(float(headings[wp]))
        d.qpos[qa[c]:qa[c] + 7] = [pos[0], pos[1], 0.04, *q]
        closest[c] = wp
    mujoco.mj_forward(m, d)

    dt = m.opt.timestep
    steps = int(args.seconds / dt)
    progress = np.array([cum[closest[c]] for c in range(n)])
    total = np.zeros(n)
    lap_acc = np.zeros(n)
    lap_start = np.zeros(n)
    laps = [[] for _ in range(n)]
    flipped_at = [None] * n
    contact_steps = np.zeros(n, dtype=int)
    contact_pairs = {}
    max_speed = np.zeros(n)
    traj = []

    for step in range(steps):
        t = step * dt
        for c in range(n):
            qp = d.qpos[qa[c]:qa[c] + 7]
            yaw, pitch, roll = quaternion_to_euler(*qp[3:])
            up_z = 1.0 - 2.0 * (qp[4] ** 2 + qp[5] ** 2)
            if flipped_at[c] is None and up_z < 0.3:
                flipped_at[c] = t
            if flipped_at[c] is not None:
                d.ctrl[fwd[c]] = 0.0
                d.ctrl[turn[c]] = 0.0
                continue
            pct = 100.0 * (progress[c] % track_len) / track_len
            snap = Snapshot(len(laps[c]), d.qvel[va[c]:va[c] + 3].copy(), yaw, pitch, roll,
                            pct, len(laps[c]) * 100 + pct, t)
            ranges = d.sensordata[sensors[c]].copy()
            speed, steer = drivers[c].process_lidar(ranges, snap)
            d.ctrl[fwd[c]] = speed
            d.ctrl[turn[c]] = steer

        mujoco.mj_step(m, d)

        touching = set()
        for k in range(d.ncon):
            con = d.contact[k]
            c1 = body_car.get(m.geom_bodyid[con.geom1])
            c2 = body_car.get(m.geom_bodyid[con.geom2])
            if c1 is not None and c2 is not None and c1 != c2 and c1 < n and c2 < n:
                touching.add((min(c1, c2), max(c1, c2)))
        for a, b in touching:
            contact_steps[a] += 1
            contact_steps[b] += 1
            key = f"{labels[a]} <-> {labels[b]}"
            contact_pairs[key] = contact_pairs.get(key, 0) + 1

        for c in range(n):
            pos = d.qpos[qa[c]:qa[c] + 2]
            cand = (closest[c] + np.arange(-10, 26)) % n_wp
            best = cand[np.argmin(np.linalg.norm(line[cand] - pos, axis=1))]
            closest[c] = best
            new_p = cum[best]
            dp = new_p - (progress[c] % track_len)
            if dp < -track_len / 2:
                dp += track_len
            elif dp > track_len / 2:
                dp -= track_len
            progress[c] += dp
            if dp > 0:
                lap_acc[c] += dp
            total[c] = progress[c] - cum[(args.start_wp + staggers[c]) % n_wp]
            if lap_acc[c] >= track_len:
                laps[c].append(round(float(t + dt - lap_start[c]), 3))
                lap_start[c] = t + dt
                lap_acc[c] -= track_len
            v = d.qvel[va[c]:va[c] + 2]
            max_speed[c] = max(max_speed[c], float(np.hypot(*v)))

        if step % args.record_every == 0:
            frame = []
            for c in range(n):
                qp = d.qpos[qa[c]:qa[c] + 7]
                yaw, _, _ = quaternion_to_euler(*qp[3:])
                frame.append([round(float(qp[0]), 3), round(float(qp[1]), 3), round(yaw, 3),
                              round(float(1.0 - 2.0 * (qp[4] ** 2 + qp[5] ** 2)), 2)])
            traj.append(frame)

    results = []
    for c in range(n):
        results.append({
            "label": labels[c],
            "spec": args.car[c].split("=", 1)[1],
            "distance_m": round(float(total[c]), 2),
            "laps": laps[c],
            "best_lap": min(laps[c]) if laps[c] else None,
            "flipped_at": flipped_at[c],
            "contact_steps": int(contact_steps[c]),
            "contact_seconds": round(float(contact_steps[c] * dt), 3),
            "max_speed": round(float(max_speed[c]), 2),
        })
    order = sorted(range(n), key=lambda c: -total[c])
    for pos, c in enumerate(order):
        results[c]["position"] = pos + 1

    summary = {"seconds": args.seconds, "track_length": round(track_len, 2), "cars": results,
               "contact_pairs": contact_pairs}
    with open(args.out + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(args.out + "_traj.json", "w") as f:
        json.dump({"dt": dt * args.record_every, "labels": labels, "line": line.round(3).tolist(),
                   "frames": traj}, f)
    for c in order:
        r = results[c]
        print(f"P{r['position']} {r['label']:<18} dist={r['distance_m']:7.2f}m laps={r['laps']} "
              f"flipped={r['flipped_at']} contact={r['contact_seconds']}s vmax={r['max_speed']}")
    print("contact pairs:", contact_pairs)
    for t in _tmpdirs:
        shutil.rmtree(t, ignore_errors=True)


if __name__ == "__main__":
    main()
