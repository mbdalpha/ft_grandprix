#!/usr/bin/env python3
# train an RL racing driver with PPO (or SAC)
#
# usage:
#   python -m rl_training.train --algo ppo --n-envs 12 --timesteps 500000
#   python -m rl_training.train --algo sac --n-envs 8 --timesteps 500000
#   python -m rl_training.train --track-dirs rendered_tracks
#
# monitor: tensorboard --logdir tb_logs/

import os
import sys
import argparse

# avoid OpenMP/BLAS thread oversubscription across SubprocVecEnv workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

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


def make_env(rank, max_speed=10.0, steer_max=0.8, action_repeat=10,
             randomise=True, track_dirs=None):
    def _init():
        env = FTGrandPrixEnv(
            project_root=PROJECT_ROOT,
            max_speed=max_speed,
            steer_max=steer_max,
            action_repeat=action_repeat,
            randomise_start=randomise,
            track_dirs=track_dirs,
        )
        env = Monitor(env)
        return env
    return _init


def main():
    parser = argparse.ArgumentParser(description="Train RL racing driver")
    parser.add_argument("--algo", choices=["sac", "ppo"], default="ppo")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--n-envs", type=int, default=12)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--max-speed", type=float, default=10.0)
    parser.add_argument("--steer-max", type=float, default=0.8)
    parser.add_argument("--action-repeat", type=int, default=10)
    parser.add_argument("--net-arch", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--track-dirs", type=str, default=None)
    parser.add_argument("--tb-log", type=str, default=None)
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

    if args.tb_log:
        os.makedirs(args.tb_log, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("best_model", exist_ok=True)

    eval_track_dirs = [track_dirs[0]] if track_dirs else None

    if args.n_envs == 1:
        env = DummyVecEnv([make_env(
            0, max_speed=args.max_speed, steer_max=args.steer_max,
            action_repeat=args.action_repeat, track_dirs=track_dirs,
        )])
    else:
        env = SubprocVecEnv([
            make_env(
                i, max_speed=args.max_speed, steer_max=args.steer_max,
                action_repeat=args.action_repeat, track_dirs=track_dirs,
            )
            for i in range(args.n_envs)
        ])

    eval_env = DummyVecEnv([make_env(
        0, max_speed=args.max_speed, steer_max=args.steer_max,
        action_repeat=args.action_repeat, randomise=False,
        track_dirs=eval_track_dirs,
    )])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="best_model/",
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(100_000 // args.n_envs, 1),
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
        if args.algo == "sac":
            policy_kwargs = dict(net_arch=args.net_arch)
            model = SAC(
                "MlpPolicy",
                env,
                learning_rate=args.lr,
                buffer_size=500_000,
                batch_size=256,
                tau=0.005,
                gamma=0.99,
                ent_coef="auto",
                train_freq=1,
                gradient_steps=max(1, args.n_envs // 2),
                learning_starts=10_000,
                policy_kwargs=policy_kwargs,
                tensorboard_log=args.tb_log,
                verbose=1,
                device=args.device,
            )
        else:
            policy_kwargs = dict(
                net_arch=dict(pi=args.net_arch, vf=args.net_arch)
            )
            # keep total rollout size ~4096-8192 transitions regardless of n_envs
            n_steps = max(4096 // args.n_envs, 128)
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=args.lr,
                n_steps=n_steps,
                batch_size=256,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                policy_kwargs=policy_kwargs,
                tensorboard_log=args.tb_log,
                verbose=1,
                device=args.device,
            )

    model.learn(total_timesteps=args.timesteps, callback=callbacks)

    model.save("final_racing_model")
    print("\nTraining complete! Model saved to final_racing_model.zip")
    print("Best model at: best_model/best_model.zip")
    print("Checkpoints at: checkpoints/")
    print(f"\nExport weights with:")
    print(
        f"  python -m rl_training.export_weights best_model/best_model.zip "
        f"--algo {args.algo} --max-speed {args.max_speed} "
        f"--steer-max {args.steer_max} --action-repeat {args.action_repeat}"
    )


if __name__ == "__main__":
    main()
