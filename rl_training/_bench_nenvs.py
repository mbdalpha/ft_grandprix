#!/usr/bin/env python3
# benchmark n_envs throughput on the current GPU
#
# tests env-only and SAC training throughput across different n_envs.
#
# usage: python -m rl_training._bench_nenvs

import os, sys, time, gc
import numpy as np

# suppress MJWarp CCD warnings at the C level
_devnull_fd = os.open(os.devnull, os.O_WRONLY)
_old_stderr = os.dup(2)
os.dup2(_devnull_fd, 2)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from rl_training.racing_env_warp import FTGrandPrixWarpEnv

os.dup2(_old_stderr, 2)
os.close(_devnull_fd)
os.close(_old_stderr)

track_dir = os.path.join(PROJECT_ROOT, 'rendered_tracks', 'track')

CANDIDATES = [32, 64, 128, 256, 384, 512, 768, 1024]
WARMUP_STEPS = 50
MEASURE_STEPS = 200
TRAIN_WARMUP = 500
TRAIN_MEASURE = 2000


import contextlib

@contextlib.contextmanager
def _suppress():
    devnull = os.open(os.devnull, os.O_WRONLY)
    old = os.dup(2)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(old, 2)
        os.close(devnull)
        os.close(old)


def bench_env_only(n_envs):
    try:
        with _suppress():
            env = FTGrandPrixWarpEnv(
                PROJECT_ROOT, n_envs=n_envs, rendered_dir=track_dir, max_speed=7.0
            )
            env.reset()

        rng = np.random.default_rng(0)

        with _suppress():
            for _ in range(WARMUP_STEPS):
                actions = rng.uniform(-1, 1, size=(n_envs, 2)).astype(np.float32)
                env.step_async(actions)
                env.step_wait()

        with _suppress():
            t0 = time.perf_counter()
            for _ in range(MEASURE_STEPS):
                actions = rng.uniform(-1, 1, size=(n_envs, 2)).astype(np.float32)
                env.step_async(actions)
                env.step_wait()
            elapsed = time.perf_counter() - t0

        total_steps = MEASURE_STEPS * n_envs
        sps = total_steps / elapsed

        try:
            import torch
            vram_mb = torch.cuda.max_memory_allocated() / 1e6
        except:
            vram_mb = -1

        del env
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except:
            pass

        return sps, elapsed, vram_mb

    except Exception as e:
        del_try_env(locals())
        return None, None, str(e)


def del_try_env(loc):
    if 'env' in loc:
        try:
            del loc['env']
        except:
            pass
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    except:
        pass


def bench_training(n_envs):
    try:
        from stable_baselines3 import SAC

        with _suppress():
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
            learning_starts=500,
            tensorboard_log=None,
            verbose=0,
            device='cuda',
        )

        with _suppress():
            model.learn(total_timesteps=TRAIN_WARMUP * n_envs)

        with _suppress():
            t0 = time.perf_counter()
            model.learn(total_timesteps=TRAIN_MEASURE * n_envs, reset_num_timesteps=False)
            elapsed = time.perf_counter() - t0

        total_steps = TRAIN_MEASURE * n_envs
        sps = total_steps / elapsed

        try:
            import torch
            vram_mb = torch.cuda.max_memory_allocated() / 1e6
        except:
            vram_mb = -1

        del model, env
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except:
            pass

        return sps, elapsed, vram_mb

    except Exception as e:
        del_try_env(locals())
        if 'model' in locals():
            try:
                del locals()['model']
            except:
                pass
        gc.collect()
        return None, None, str(e)


def get_gpu_info():
    try:
        import torch
        name = torch.cuda.get_device_name(0)
        total_vram = torch.cuda.get_device_properties(0).total_mem / 1e9
        return name, total_vram
    except:
        return "Unknown", 0


def main():
    gpu_name, total_vram = get_gpu_info()
    print(f"GPU: {gpu_name} ({total_vram:.1f} GB VRAM)")
    print(f"Track: {track_dir}")
    print()

    # env-only throughput
    print("=" * 72)
    print("PHASE 1: raw env stepping (no RL)")
    print(f"  {WARMUP_STEPS} warmup, {MEASURE_STEPS} measured per config")
    print("=" * 72)
    print(f"{'n_envs':>8} | {'steps/sec':>12} | {'time (s)':>10} | {'status'}")
    print("-" * 72)

    env_results = []
    for n in CANDIDATES:
        print(f"{n:>8} | ", end="", flush=True)
        sps, elapsed, vram = bench_env_only(n)
        if sps is not None:
            print(f"{sps:>12,.0f} | {elapsed:>10.2f} | OK")
            env_results.append((n, sps, elapsed))
        else:
            print(f"{'FAIL':>12} | {'':>10} | {vram}")
            break

    if env_results:
        best_n, best_sps, _ = max(env_results, key=lambda x: x[1])
        print(f"\n  >>> Best env throughput: n_envs={best_n} at {best_sps:,.0f} steps/sec")

    # SAC training throughput
    print()
    print("=" * 72)
    print("PHASE 2: SAC training (env + gradients)")
    print(f"  {TRAIN_WARMUP}*n warmup, {TRAIN_MEASURE}*n measured per config")
    print("=" * 72)
    print(f"{'n_envs':>8} | {'steps/sec':>12} | {'time (s)':>10} | {'status'}")
    print("-" * 72)

    train_results = []
    train_candidates = [c for c in CANDIDATES if c <= 512]
    if env_results:
        best_n = max(env_results, key=lambda x: x[1])[0]
        if best_n not in train_candidates and best_n <= 1024:
            train_candidates.append(best_n)
            train_candidates.sort()

    for n in train_candidates:
        print(f"{n:>8} | ", end="", flush=True)
        sps, elapsed, vram = bench_training(n)
        if sps is not None:
            print(f"{sps:>12,.0f} | {elapsed:>10.2f} | OK")
            train_results.append((n, sps, elapsed))
        else:
            print(f"{'FAIL':>12} | {'':>10} | {vram}")
            break

    if train_results:
        best_n, best_sps, _ = max(train_results, key=lambda x: x[1])
        print(f"\n  >>> Best training throughput: n_envs={best_n} at {best_sps:,.0f} steps/sec")

    # colab extrapolation
    print()
    print("=" * 72)
    print("COLAB EXTRAPOLATION")
    print("=" * 72)

    if env_results and train_results:
        best_env_n, best_env_sps, _ = max(env_results, key=lambda x: x[1])
        best_train_n, best_train_sps, _ = max(train_results, key=lambda x: x[1])

        print(f"\n  this GPU:")
        print(f"    optimal n_envs (env-only):  {best_env_n}")
        print(f"    optimal n_envs (training):  {best_train_n}")
        print(f"    peak env throughput:         {best_env_sps:,.0f} steps/sec")
        print(f"    peak training throughput:    {best_train_sps:,.0f} steps/sec")

        colab_gpus = [
            ("T4 (Colab Free)",     16,  2560, 70),
            ("V100 (Colab Pro)",    16,  5120, 300),
            ("A100 (Colab Pro+)",   40,  6912, 400),
            ("L4 (Colab)",          24,  7424, 72),
        ]

        base_vram = 6.0
        base_cores = 3840

        print(f"\n  extrapolated colab estimates:")
        print(f"  {'GPU':<25} | {'VRAM':>6} | {'est n_envs':>12} | {'est train sps':>16}")
        print(f"  {'-'*25}-+-{'-'*6}-+-{'-'*12}-+-{'-'*16}")

        for name, vram, cores, tdp in colab_gpus:
            vram_ratio = vram / base_vram
            core_ratio = cores / base_cores
            est_n = int(best_train_n * vram_ratio)
            est_n = max(64, min(4096, round(est_n / 64) * 64))
            est_sps = best_train_sps * vram_ratio * (core_ratio ** 0.5)
            print(f"  {name:<25} | {vram:>4} GB | {est_n:>12} | {est_sps:>13,.0f}/s")

        print()
        print("  note: rough estimates. actual performance depends on memory")
        print("  bandwidth, kernel occupancy, and thermal throttling.")


if __name__ == "__main__":
    main()
