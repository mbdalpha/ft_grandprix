#!/usr/bin/env python3
# Train a multi-car RL racing driver on GPU via MuJoCo Warp
#   --mode clean  : fast zero-contact overtaker
#   --mode battle : fast combat racer that flips opponent cars while staying upright!

import os
import sys
import math
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CallbackList
from rl_training.racing_env_multicar_warp import FTGrandPrixMultiCarWarpEnv


class MultiCarStatsCallback(BaseCallback):
    def __init__(self, log_every=5):
        super().__init__()
        self.log_every = log_every
        self._iters = 0

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self._iters += 1
        if self._iters % self.log_every == 0:
            env = self.training_env
            print(
                f"  [multicar:{env.mode}] steps={self.num_timesteps:,} | "
                f"opp_flips={env._total_opp_flips} | self_flips={env._total_self_flips} | "
                f"contacts={env._total_contacts}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["clean", "battle"], required=True)
    parser.add_argument("--rendered-dir", type=str, default="rendered_tracks/track_4car")
    parser.add_argument("--resume", type=str, required=True)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--eval-envs", type=int, default=16)
    parser.add_argument("--eval-freq", type=int, default=200_000)
    parser.add_argument("--max-speed", type=float, default=20.0)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--reset-std", type=float, default=0.40)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or f"best_model_{args.mode}"
    os.makedirs(out_dir, exist_ok=True)

    print(f"Creating {args.n_envs} 4-car GPU envs (mode={args.mode}) ...", flush=True)
    env = FTGrandPrixMultiCarWarpEnv(
        rendered_dir=args.rendered_dir,
        n_envs=args.n_envs,
        mode=args.mode,
        max_speed=args.max_speed,
        randomise_start=True,
    )
    eval_env = FTGrandPrixMultiCarWarpEnv(
        rendered_dir=args.rendered_dir,
        n_envs=args.eval_envs,
        mode=args.mode,
        max_speed=args.max_speed,
        randomise_start=False,
    )

    custom_objects = {
        "learning_rate": args.lr,
        "lr_schedule": lambda _: args.lr,
        "clip_range": lambda _: args.clip_range,
    }
    model = PPO.load(args.resume, env=env, device=args.device, custom_objects=custom_objects)
    model.learning_rate = args.lr
    model.lr_schedule = lambda _: args.lr
    model.clip_range = lambda _: args.clip_range
    model.ent_coef = args.ent_coef
    if args.reset_std is not None and hasattr(model.policy, "log_std"):
        with torch.no_grad():
            model.policy.log_std.fill_(math.log(args.reset_std))
        print(f"Reset PPO policy std to {args.reset_std}", flush=True)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=out_dir,
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.eval_envs,
        deterministic=True,
        verbose=1,
    )
    stats_cb = MultiCarStatsCallback(log_every=5)
    model.learn(total_timesteps=args.timesteps, callback=CallbackList([eval_cb, stats_cb]))

    final_path = os.path.join(out_dir, f"final_{args.mode}")
    model.save(final_path)
    print(f"\nDone! Saved best -> {out_dir}/best_model.zip and final -> {final_path}.zip", flush=True)


if __name__ == "__main__":
    main()
