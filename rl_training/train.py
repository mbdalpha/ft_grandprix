#!/usr/bin/env python3
# train an RL racing driver with SAC (or PPO)
#
# usage:
#   python -m rl_training.train
#   python -m rl_training.train --algo ppo
#   python -m rl_training.train --timesteps 500000
#   python -m rl_training.train --resume checkpoints/latest
#   python -m rl_training.train --track-dirs rendered_tracks
#
# monitor: tensorboard --logdir tb_logs/

import os
import sys
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from stable_baselines3 import SAC, PPO
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rl_training.racing_env import FTGrandPrixEnv


def _discover_track_dirs(parent_dir):
    track_dirs = []
    for name in sorted(os.listdir(parent_dir)):
        d = os.path.join(parent_dir, name)
        if os.path.isdir(d) and not name.startswith("_"):
            if os.path.exists(os.path.join(d, "car_training.xml")) or \
               os.path.exists(os.path.join(d, "car.xml")):
                track_dirs.append(d)
    return track_dirs


def make_env(rank, max_speed=7.0, action_repeat=10, randomise=True,
             track_dirs=None):
    def _init():
        env = FTGrandPrixEnv(
            project_root=PROJECT_ROOT,
            max_speed=max_speed,
            action_repeat=action_repeat,
            randomise_start=randomise,
            track_dirs=track_dirs,
        )
        env = Monitor(env)
        return env
    return _init


def main():
    parser = argparse.ArgumentParser(description="Train RL racing driver")
    parser.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--max-speed", type=float, default=7.0)
    parser.add_argument("--net-arch", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--track-dirs", type=str, default=None)
    args = parser.parse_args()

    track_dirs = None
    if args.track_dirs:
        track_dirs = _discover_track_dirs(args.track_dirs)
        if track_dirs:
            print(f"Multi-track training with {len(track_dirs)} tracks:")
            for td in track_dirs:
                print(f"  - {os.path.basename(td)}")
        else:
            print(f"WARNING: No tracks found in {args.track_dirs}, using single-track mode")
            track_dirs = None

    os.makedirs("tb_logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("best_model", exist_ok=True)

    if args.n_envs == 1:
        env = DummyVecEnv([make_env(0, max_speed=args.max_speed,
                                    track_dirs=track_dirs)])
        eval_env = DummyVecEnv([make_env(0, max_speed=args.max_speed, randomise=False)])
    else:
        env = SubprocVecEnv([
            make_env(i, max_speed=args.max_speed, track_dirs=track_dirs)
            for i in range(args.n_envs)
        ])
        eval_env = DummyVecEnv([make_env(0, max_speed=args.max_speed, randomise=False)])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="best_model/",
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        verbose=1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(50_000 // args.n_envs, 1),
        save_path="checkpoints/",
        name_prefix="racing",
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    if args.resume:
        print(f"Resuming from {args.resume}")
        if args.algo == "sac":
            model = SAC.load(args.resume, env=env, device=args.device)
        else:
            model = PPO.load(args.resume, env=env, device=args.device)
        model.learning_rate = args.lr
    else:
        policy_kwargs = dict(net_arch=args.net_arch)
        if args.algo == "sac":
            model = SAC(
                "MlpPolicy",
                env,
                learning_rate=args.lr,
                buffer_size=1_000_000,
                batch_size=256,
                tau=0.005,
                gamma=0.99,
                ent_coef="auto",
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
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                policy_kwargs=policy_kwargs,
                tensorboard_log="tb_logs/",
                verbose=1,
                device=args.device,
            )

    model.learn(total_timesteps=args.timesteps, callback=callbacks)

    model.save("final_racing_model")
    print("\nTraining complete! Model saved to final_racing_model.zip")
    print("Best model at: best_model/best_model.zip")
    print("Checkpoints at: checkpoints/")


if __name__ == "__main__":
    main()
