#!/usr/bin/env python3
# export trained SAC/PPO actor weights for numpy inference
#
# usage:
#   python -m rl_training.export_weights best_model/best_model.zip
#   python -m rl_training.export_weights final_racing_model.zip --output drivers/rl_weights.npz

import os
import sys
import argparse
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from stable_baselines3 import SAC, PPO


def export_sac(model_path, output_path):
    model = SAC.load(model_path)
    policy = model.policy

    params = {}

    for name, param in policy.actor.latent_pi.named_parameters():
        key = f"latent_pi.{name}"
        params[key] = param.detach().cpu().numpy()

    for name, param in policy.actor.mu.named_parameters():
        key = f"mu.{name}"
        params[key] = param.detach().cpu().numpy()

    # obs normalisation stats if using VecNormalize
    if hasattr(model, "get_vec_normalize_env") and model.get_vec_normalize_env() is not None:
        vec_norm = model.get_vec_normalize_env()
        params["obs_mean"] = vec_norm.obs_rms.mean.astype(np.float32)
        params["obs_var"] = vec_norm.obs_rms.var.astype(np.float32)

    np.savez(output_path, **params)
    print(f"Exported {len(params)} parameter arrays to {output_path}")
    print("\nLayer shapes:")
    for k, v in params.items():
        print(f"  {k}: {v.shape}")

    return params


def export_ppo(model_path, output_path):
    model = PPO.load(model_path)
    policy = model.policy

    params = {}
    for name, param in policy.mlp_extractor.policy_net.named_parameters():
        key = f"policy_net.{name}"
        params[key] = param.detach().cpu().numpy()

    for name, param in policy.action_net.named_parameters():
        key = f"action_net.{name}"
        params[key] = param.detach().cpu().numpy()

    np.savez(output_path, **params)
    print(f"Exported {len(params)} parameter arrays to {output_path}")
    print("\nLayer shapes:")
    for k, v in params.items():
        print(f"  {k}: {v.shape}")

    return params


def generate_driver_snippet(params, algo="sac"):
    print("\n" + "=" * 60)
    print("Paste this into your driver file (or use np.load):")
    print("=" * 60)
    print()
    print('import numpy as np')
    print()
    print(f'# weights from {algo.upper()} model')
    print('_w = np.load("drivers/rl_weights.npz")')
    print()

    weight_keys = sorted([k for k in params if "weight" in k])
    bias_keys = sorted([k for k in params if "bias" in k])

    for i, (wk, bk) in enumerate(zip(weight_keys, bias_keys)):
        print(f'W{i} = _w["{wk}"]  # {params[wk].shape}')
        print(f'b{i} = _w["{bk}"]  # {params[bk].shape}')
    print()
    print('def relu(x): return np.maximum(0, x)')
    print()
    print('def forward(obs):')
    print('    x = obs')
    for i in range(len(weight_keys)):
        if i < len(weight_keys) - 1:
            print(f'    x = relu(W{i} @ x + b{i})')
        else:
            print(f'    x = W{i} @ x + b{i}')
    if algo == "sac":
        print('    return np.tanh(x)  # SAC squashing')
    else:
        print('    return np.tanh(x)')


def main():
    parser = argparse.ArgumentParser(description="Export trained model weights")
    parser.add_argument("model_path")
    parser.add_argument("--output", "-o", default="drivers/rl_weights.npz")
    parser.add_argument("--algo", choices=["sac", "ppo"], default="sac")
    args = parser.parse_args()

    if args.algo == "sac":
        params = export_sac(args.model_path, args.output)
    else:
        params = export_ppo(args.model_path, args.output)

    generate_driver_snippet(params, args.algo)


if __name__ == "__main__":
    main()
