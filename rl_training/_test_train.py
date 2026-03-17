#!/usr/bin/env python3
# quick 10K-step training smoke test

import os, sys, numpy as np

# suppress MJWarp CCD warnings
_devnull_fd = os.open(os.devnull, os.O_WRONLY)
_old_stderr = os.dup(2)
os.dup2(_devnull_fd, 2)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from rl_training.racing_env_warp import FTGrandPrixWarpEnv
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

os.dup2(_old_stderr, 2)
os.close(_devnull_fd)
os.close(_old_stderr)

track_dir = os.path.join(PROJECT_ROOT, 'rendered_tracks', 'track')
n_envs = 64


class EpStatsCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self._ep_lengths = []
        self._ep_rewards = []
        self._current_rewards = None
        self._current_lengths = None

    def _on_training_start(self):
        self._current_rewards = np.zeros(self.training_env.num_envs)
        self._current_lengths = np.zeros(self.training_env.num_envs, dtype=int)

    def _on_step(self):
        self._current_rewards += self.locals['rewards']
        self._current_lengths += 1
        for i in np.where(self.locals['dones'])[0]:
            self._ep_lengths.append(self._current_lengths[i])
            self._ep_rewards.append(self._current_rewards[i])
            self._current_rewards[i] = 0
            self._current_lengths[i] = 0

        step = self.num_timesteps
        if step % (2000 * n_envs) < n_envs and len(self._ep_lengths) > 0:
            recent = min(200, len(self._ep_lengths))
            lens = self._ep_lengths[-recent:]
            rews = self._ep_rewards[-recent:]
            print(f'  step {step:>8,d} | eps: {len(self._ep_lengths):>5d} | '
                  f'mean_len: {np.mean(lens):6.1f} | '
                  f'mean_rew: {np.mean(rews):8.1f} | '
                  f'max_len: {max(lens):>4d}', flush=True)
        return True


# suppress stderr during env creation
devnull = os.open(os.devnull, os.O_WRONLY)
old_err = os.dup(2)
os.dup2(devnull, 2)

print(f'Creating {n_envs} envs...', flush=True)
env = FTGrandPrixWarpEnv(PROJECT_ROOT, n_envs=n_envs, rendered_dir=track_dir, max_speed=7.0)

os.dup2(old_err, 2)
os.close(devnull)
os.close(old_err)

print('Creating SAC model...', flush=True)
model = SAC(
    'MlpPolicy', env,
    learning_rate=3e-4,
    buffer_size=100_000,
    batch_size=256,
    tau=0.005, gamma=0.99,
    ent_coef='auto',
    learning_starts=2000,
    tensorboard_log=None,
    verbose=0,
    device='cuda',
)

cb = EpStatsCallback()
total_env_steps = 10_000 * n_envs

print(f'Training for {total_env_steps:,} env steps...', flush=True)

devnull = os.open(os.devnull, os.O_WRONLY)
old_err = os.dup(2)
os.dup2(devnull, 2)

model.learn(total_timesteps=total_env_steps, callback=cb)

os.dup2(old_err, 2)
os.close(devnull)
os.close(old_err)

print(f'\n=== final stats (last 200 episodes) ===', flush=True)
final_n = min(200, len(cb._ep_lengths))
final_lens = cb._ep_lengths[-final_n:]
final_rews = cb._ep_rewards[-final_n:]
print(f'  total episodes: {len(cb._ep_lengths)}')
print(f'  mean ep length: {np.mean(final_lens):.1f}')
print(f'  mean ep reward: {np.mean(final_rews):.1f}')
print(f'  max ep length:  {max(final_lens)}')
print(f'  min ep length:  {min(final_lens)}')

if len(cb._ep_lengths) >= 400:
    early = cb._ep_lengths[:200]
    late = cb._ep_lengths[-200:]
    print(f'\n  early 200 eps mean length: {np.mean(early):.1f}')
    print(f'  late  200 eps mean length: {np.mean(late):.1f}')
    if np.mean(late) > np.mean(early) * 1.1:
        print('  *** learning signal detected: episodes getting longer ***')

if np.mean(final_lens) < 5:
    print('\n*** FAIL: episode length collapsed — auto-reset broken ***')
elif np.mean(final_lens) > 20:
    print('\n*** PASS: episodes surviving well, no collapse ***')
