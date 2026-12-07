#!/usr/bin/env python3
# export trained SAC/PPO actor weights for numpy inference
#
# usage:
#   python -m rl_training.export_weights best_model/best_model.zip
#   python -m rl_training.export_weights final_racing_model.zip --algo ppo --output drivers/rl_weights.npz

import os
import sys
import argparse
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import torch.nn as nn
from stable_baselines3 import SAC, PPO


def _activation_name(module_list):
    for m in module_list.modules():
        if isinstance(m, nn.Tanh):
            return "tanh"
        if isinstance(m, nn.ReLU):
            return "relu"
        if isinstance(m, nn.ELU):
            return "elu"
    return "relu"


def _extract_linear_layers(modules):
    layers = []
    for mod in modules:
        for m in mod.modules():
            if isinstance(m, nn.Linear):
                layers.append((
                    m.weight.detach().cpu().numpy().astype(np.float32),
                    m.bias.detach().cpu().numpy().astype(np.float32),
                ))
    return layers


def _save_exported(layers, output_path, algo, activation, squash_output, meta, vec_norm=None):
    params = {}
    for i, (W, b) in enumerate(layers):
        params[f"layer_{i}_weight"] = W
        params[f"layer_{i}_bias"] = b

    params["meta_num_layers"] = np.array(len(layers), dtype=np.int32)
    params["meta_algo"] = np.array(algo)
    params["meta_activation"] = np.array(activation)
    params["meta_squash_output"] = np.array(squash_output, dtype=np.bool_)
    params["meta_max_speed"] = np.array(meta["max_speed"], dtype=np.float32)
    params["meta_min_speed"] = np.array(meta.get("min_speed", 0.0), dtype=np.float32)
    params["meta_steer_max"] = np.array(meta["steer_max"], dtype=np.float32)
    params["meta_max_range"] = np.array(meta["max_range"], dtype=np.float32)
    params["meta_action_repeat"] = np.array(meta["action_repeat"], dtype=np.int32)
    params["meta_timestep"] = np.array(meta["timestep"], dtype=np.float32)

    if vec_norm is not None:
        params["obs_mean"] = vec_norm.obs_rms.mean.astype(np.float32)
        params["obs_var"] = vec_norm.obs_rms.var.astype(np.float32)

    np.savez(output_path, **params)
    print(f"Exported {len(layers)} layers ({algo.upper()}, act={activation}, squash={squash_output}) to {output_path}")
    for i, (W, b) in enumerate(layers):
        print(f"  layer_{i}: W={W.shape}, b={b.shape}")
    print(f"  meta: {meta}")
    return params


def export_sac(model_path, output_path, meta):
    model = SAC.load(model_path, device="cpu")
    policy = model.policy
    layers = _extract_linear_layers([policy.actor.latent_pi, policy.actor.mu])
    activation = _activation_name(policy.actor.latent_pi)
    vec_norm = model.get_vec_normalize_env() if hasattr(model, "get_vec_normalize_env") else None
    return _save_exported(
        layers, output_path, algo="sac", activation=activation,
        squash_output=True, meta=meta, vec_norm=vec_norm,
    )


def export_ppo(model_path, output_path, meta):
    model = PPO.load(model_path, device="cpu")
    policy = model.policy
    layers = _extract_linear_layers([policy.mlp_extractor.policy_net, policy.action_net])
    activation = _activation_name(policy.mlp_extractor.policy_net)
    vec_norm = model.get_vec_normalize_env() if hasattr(model, "get_vec_normalize_env") else None
    return _save_exported(
        layers, output_path, algo="ppo", activation=activation,
        squash_output=False, meta=meta, vec_norm=vec_norm,
    )


def main():
    parser = argparse.ArgumentParser(description="Export trained model weights")
    parser.add_argument("model_path")
    parser.add_argument("--output", "-o", default="drivers/rl_weights.npz")
    parser.add_argument("--algo", choices=["sac", "ppo"], default="ppo")
    parser.add_argument("--max-speed", type=float, default=20.0)
    parser.add_argument("--min-speed", type=float, default=-5.0)
    parser.add_argument("--steer-max", type=float, default=1.0)
    parser.add_argument("--max-range", type=float, default=20.0)
    parser.add_argument("--action-repeat", type=int, default=5)
    parser.add_argument("--timestep", type=float, default=0.004)
    args = parser.parse_args()

    meta = {
        "max_speed": args.max_speed,
        "min_speed": args.min_speed,
        "steer_max": args.steer_max,
        "max_range": args.max_range,
        "action_repeat": args.action_repeat,
        "timestep": args.timestep,
    }

    if args.algo == "sac":
        export_sac(args.model_path, args.output, meta)
    else:
        export_ppo(args.model_path, args.output, meta)


if __name__ == "__main__":
    main()
