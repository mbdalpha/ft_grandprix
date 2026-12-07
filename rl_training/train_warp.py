#!/usr/bin/env python3
# train an RL racing driver using MJWarp GPU-accelerated physics
#
# GPU-batched alternative to train.py — hundreds of parallel envs on one GPU.
# same weight format, same export_weights.py and drivers/rl_driver.py.
#
# usage:
#   python -m rl_training.train_warp
#   python -m rl_training.train_warp --algo ppo
#   python -m rl_training.train_warp --timesteps 500000
#   python -m rl_training.train_warp --n-envs 512
#   python -m rl_training.train_warp --resume checkpoints_warp/latest
#   python -m rl_training.train_warp --track-dirs rendered_tracks
#
# monitor: tensorboard --logdir tb_logs/
#
# requires: pip install mujoco mujoco-warp warp-lang stable-baselines3 gymnasium svg.path torch

import os
import sys
import gc
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)

from rl_training.racing_env_warp import FTGrandPrixWarpEnv


def _discover_track_dirs(parent_dir):
    track_dirs = []
    for name in sorted(os.listdir(parent_dir)):
        d = os.path.join(parent_dir, name)
        if os.path.isdir(d) and not name.startswith("_"):
            if os.path.exists(os.path.join(d, "car_training.xml")) or \
               os.path.exists(os.path.join(d, "car.xml")):
                track_dirs.append(d)
    return track_dirs


def main():
    parser = argparse.ArgumentParser(
        description="Train RL racing driver (MJWarp GPU-batched)"
    )
    parser.add_argument("--algo", choices=["sac", "ppo"], default="ppo")
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--n-envs", type=int, default=256)
    parser.add_argument("--eval-envs", type=int, default=16)
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument("--max-speed", type=float, default=10.0)
    parser.add_argument("--net-arch", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--reset-std", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--track-dirs", type=str, default=None)
    parser.add_argument("--track-rotate-freq", type=int, default=200_000)
    args = parser.parse_args()

    track_dirs = None
    if args.track_dirs:
        track_dirs = _discover_track_dirs(args.track_dirs)
        if track_dirs:
            print(f"Multi-track training with {len(track_dirs)} tracks:")
            for td in track_dirs:
                print(f"  - {os.path.basename(td)}")
            print(f"Track rotation every {args.track_rotate_freq} steps")
        else:
            print(f"WARNING: No tracks found in {args.track_dirs}, using single-track mode")
            track_dirs = None

    os.makedirs("tb_logs", exist_ok=True)
    os.makedirs("checkpoints_warp", exist_ok=True)
    os.makedirs("best_model_warp", exist_ok=True)

    rng = np.random.default_rng(42)
    first_track_dir = track_dirs[0] if track_dirs else None

    print(f"Creating {args.n_envs} GPU-batched training environments ...")
    env = FTGrandPrixWarpEnv(
        project_root=PROJECT_ROOT,
        n_envs=args.n_envs,
        max_speed=args.max_speed,
        rendered_dir=first_track_dir,
        randomise_start=True,
    )

    print(f"Creating {args.eval_envs} GPU-batched eval environments ...")
    eval_env = FTGrandPrixWarpEnv(
        project_root=PROJECT_ROOT,
        n_envs=args.eval_envs,
        max_speed=args.max_speed,
        rendered_dir=first_track_dir,
        randomise_start=False,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="best_model_warp/",
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.eval_envs,
        deterministic=True,
        verbose=1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(50_000 // args.n_envs, 1),
        save_path="checkpoints_warp/",
        name_prefix="racing_warp",
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    if args.resume:
        print(f"Resuming from {args.resume} (lr={args.lr}, clip_range={args.clip_range})")
        Algo = SAC if args.algo == "sac" else PPO
        custom_objects = {
            "learning_rate": args.lr,
            "lr_schedule": lambda _: args.lr,
        }
        if args.algo == "ppo":
            custom_objects["clip_range"] = lambda _: args.clip_range
        model = Algo.load(args.resume, env=env, device=args.device, custom_objects=custom_objects)
        model.learning_rate = args.lr
        model.lr_schedule = lambda _: args.lr
        if args.algo == "ppo":
            model.clip_range = lambda _: args.clip_range
            model.ent_coef = args.ent_coef
            if args.reset_std is not None and hasattr(model.policy, "log_std"):
                import math, torch
                with torch.no_grad():
                    model.policy.log_std.fill_(math.log(args.reset_std))
                print(f"Reset PPO policy std to {args.reset_std}")
    else:
        policy_kwargs = dict(net_arch=args.net_arch)

        if args.algo == "sac":
            model = SAC(
                "MlpPolicy",
                env,
                learning_rate=args.lr,
                buffer_size=1_000_000,
                batch_size=512,
                tau=0.005,
                gamma=0.99,
                ent_coef="auto",
                train_freq=1,
                gradient_steps=max(1, args.n_envs // 4),
                learning_starts=10_000,
                policy_kwargs=policy_kwargs,
                tensorboard_log="tb_logs/",
                verbose=1,
                device=args.device,
            )
        else:
            policy_kwargs = dict(
                net_arch=dict(pi=args.net_arch, vf=args.net_arch)
            )
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=args.lr,
                n_steps=128,
                batch_size=1024,
                n_epochs=6,
                gamma=0.995,
                gae_lambda=0.95,
                clip_range=args.clip_range,
                ent_coef=args.ent_coef,
                policy_kwargs=policy_kwargs,
                tensorboard_log="tb_logs/",
                verbose=1,
                device=args.device,
            )

    if track_dirs and len(track_dirs) > 1:
        _train_with_rotation(
            model, track_dirs, rng, args.timesteps, args, callbacks,
            eval_callback,
        )
    else:
        model.learn(total_timesteps=args.timesteps, callback=callbacks)

    model.save("final_racing_model_warp")
    print("\nTraining complete!")
    print("  Final model : final_racing_model_warp.zip")
    print("  Best model  : best_model_warp/best_model.zip")
    print("  Checkpoints : checkpoints_warp/")
    print("\nExport weights with:")
    print("  python -m rl_training.export_weights final_racing_model_warp.zip")


def _train_with_rotation(model, track_dirs, rng, total_steps, args, callbacks,
                         eval_callback):
    # every track_rotate_freq steps, pick a random track and swap envs
    rotate_freq = args.track_rotate_freq
    steps_done = 0

    while steps_done < total_steps:
        track_dir = rng.choice(track_dirs)
        track_name = os.path.basename(track_dir)
        chunk_steps = min(rotate_freq, total_steps - steps_done)

        print(f"\n  Track rotation → {track_name} ({chunk_steps} steps)")

        old_env = model.get_env()
        env = FTGrandPrixWarpEnv(
            project_root=PROJECT_ROOT,
            n_envs=args.n_envs,
            max_speed=args.max_speed,
            rendered_dir=track_dir,
        )
        model.set_env(env)
        if old_env is not None:
            old_env.close()
            del old_env
            gc.collect()

        model.learn(
            total_timesteps=chunk_steps,
            callback=callbacks,
            reset_num_timesteps=False,
        )
        steps_done += chunk_steps


if __name__ == "__main__":
    main()
