#!/usr/bin/env python3
# benchmark SAC training throughput at different n_envs values
# lean version — short runs, fewer candidates

import os, sys, time, gc
import numpy as np

# suppress stderr completely at process level
devnull_fd = os.open(os.devnull, os.O_WRONLY)
old_stderr_fd = os.dup(2)
os.dup2(devnull_fd, 2)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import torch
from rl_training.racing_env_warp import FTGrandPrixWarpEnv
from stable_baselines3 import SAC

os.dup2(old_stderr_fd, 2)
os.close(devnull_fd)
os.close(old_stderr_fd)

track_dir = os.path.join(PROJECT_ROOT, 'rendered_tracks', 'track')

gpu_name = torch.cuda.get_device_name(0)
total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

results_file = os.path.join(PROJECT_ROOT, 'bench_results.txt')

CANDIDATES = [64, 128, 256, 384, 512, 768]
WARMUP_AGENT_STEPS = 300
MEASURE_AGENT_STEPS = 500


def run_one(n_envs):
    torch.cuda.reset_peak_memory_stats()
    try:
        dn = os.open(os.devnull, os.O_WRONLY)
        oe = os.dup(2)
        os.dup2(dn, 2)

        env = FTGrandPrixWarpEnv(
            PROJECT_ROOT, n_envs=n_envs, rendered_dir=track_dir, max_speed=7.0
        )
        model = SAC(
            'MlpPolicy', env,
            learning_rate=3e-4,
            buffer_size=50_000,
            batch_size=256,
            tau=0.005, gamma=0.99,
            ent_coef='auto',
            learning_starts=200,
            tensorboard_log=None,
            verbose=0,
            device='cuda',
        )

        model.learn(total_timesteps=WARMUP_AGENT_STEPS * n_envs)

        t0 = time.perf_counter()
        model.learn(
            total_timesteps=MEASURE_AGENT_STEPS * n_envs,
            reset_num_timesteps=False,
        )
        elapsed = time.perf_counter() - t0

        os.dup2(oe, 2)
        os.close(dn)
        os.close(oe)

        total_env_steps = MEASURE_AGENT_STEPS * n_envs
        sps = total_env_steps / elapsed
        vram_mb = torch.cuda.max_memory_allocated() / 1e6

        del model, env
        gc.collect()
        torch.cuda.empty_cache()

        return sps, vram_mb

    except Exception as e:
        try:
            os.dup2(oe, 2)
            os.close(dn)
            os.close(oe)
        except:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        return None, str(e)


def main():
    lines = []
    lines.append(f"GPU: {gpu_name} ({total_vram_gb:.1f} GB)")
    lines.append("")
    lines.append("SAC Training Throughput Benchmark")
    lines.append(f"  warmup: {WARMUP_AGENT_STEPS} agent steps, measure: {MEASURE_AGENT_STEPS} agent steps")
    lines.append("")
    lines.append(f"{'n_envs':>8} | {'env_steps/s':>12} | {'VRAM (MB)':>10} | {'status'}")
    lines.append("-" * 56)

    results = []

    for n in CANDIDATES:
        print(f"Testing n_envs={n}...", flush=True)
        sps, info = run_one(n)
        if sps is not None:
            line = f"{n:>8} | {sps:>12,.0f} | {info:>10,.0f} | OK"
            lines.append(line)
            results.append((n, sps, info))
            print(f"  n_envs={n}: {sps:,.0f} steps/sec, {info:.0f} MB VRAM", flush=True)
        else:
            line = f"{n:>8} | {'OOM/FAIL':>12} | {'':>10} | {info[:40]}"
            lines.append(line)
            print(f"  n_envs={n}: FAILED - {info[:60]}", flush=True)
            break

    if results:
        best_n, best_sps, best_vram = max(results, key=lambda x: x[1])
        lines.append("")
        lines.append(f">>> OPTIMAL n_envs = {best_n}  ({best_sps:,.0f} env steps/sec, {best_vram:.0f} MB VRAM)")

        lines.append("")
        lines.append("=" * 56)
        lines.append("COLAB EXTRAPOLATION")
        lines.append("=" * 56)
        lines.append("")

        base_vram = total_vram_gb
        base_cores = 3840

        colab_gpus = [
            ("T4 (Free tier)",   16,  2560),
            ("L4 (Standard)",    24,  7424),
            ("V100 (Pro)",       16,  5120),
            ("A100 (Pro+)",      40,  6912),
        ]

        lines.append(f"  base: {gpu_name} ({base_vram:.0f} GB) → optimal n_envs={best_n}, {best_sps:,.0f} sps")
        lines.append("")
        lines.append(f"  {'GPU':<22} | {'VRAM':>6} | {'est n_envs':>10} | {'est sps':>12} | {'vs base':>8}")
        lines.append(f"  {'-'*22}-+-{'-'*6}-+-{'-'*10}-+-{'-'*12}-+-{'-'*8}")

        for name, vram, cores in colab_gpus:
            vram_ratio = vram / base_vram
            core_ratio = cores / base_cores
            est_n = int(best_n * vram_ratio)
            est_n = max(64, round(est_n / 64) * 64)
            est_sps = best_sps * vram_ratio * (core_ratio ** 0.5)
            speedup = est_sps / best_sps

            lines.append(
                f"  {name:<22} | {vram:>4} GB | {est_n:>10} | {est_sps:>10,.0f}/s | {speedup:>6.1f}x"
            )

        lines.append("")
        lines.append("  note: rough estimates, +-30% depending on bandwidth & thermals")

    output = "\n".join(lines)
    with open(results_file, 'w') as f:
        f.write(output + "\n")

    print("\n" + output, flush=True)
    print(f"\nResults saved to: {results_file}", flush=True)


if __name__ == "__main__":
    main()
