# ft-grandprix

This is the code I wrote in preparation for Formula Trinity X OpenAI's AI GP. The simulator is [FT-Autonomous/ft_grandprix](https://github.com/FT-Autonomous/ft_grandprix).

## drivers

- **rr_reactive.py** — PID wall-follower. estimates the car's angle relative to the walls using two pairs of lidar beams and uses a PID controller to stay centered. speed is based on distance to the wall ahead. this is the driver I used in the competition.
- **rr_follow_the_gap.py** — follow-the-gap with wall avoidance and corner anticipation. tracks which direction the gap is shifting over time to steer into corners early.
- **follow_the_gap.py** — basic follow-the-gap with a dead-reckoning map built from lidar. plots the walls and trajectory with matplotlib.
- **rl_driver.py** — numpy inference driver for the PPO-trained policy network, with a time-to-collision shield for racing other cars and a gap-follow fallback if no weights are loaded. the trained weights aren't in the repo, so train and export your own first.

## rl_training

PPO/SAC reinforcement learning pipeline for training a racing driver in a headless MuJoCo environment.

- **racing_env.py** — single-env gymnasium wrapper around the ft_grandprix sim. handles raceline progress tracking, reward shaping, and lap detection.
- **racing_env_warp.py** — GPU-batched version using MuJoCo Warp. runs hundreds of parallel physics worlds on one GPU. implements the SB3 VecEnv interface.
- **train.py** — training script using stable-baselines3 SAC/PPO with eval and checkpoint callbacks.
- **train_warp.py** — same but for the GPU-batched env, with multi-track rotation support.
- **racing_env_multicar_warp.py** — 4-car version of the GPU env, with pure-pursuit opponents.
- **train_multicar_warp.py** — fine-tunes a solo policy against other cars, in clean or battle mode.
- **race4.py** — headless 4-car race that tracks laps, contact and flips.
- **export_weights.py** — exports the trained policy network weights to a .npz file for numpy inference in rl_driver.py.
- **generate_training_model.py** — strips icon textures from the sim's MJCF model so it loads headlessly.
- **generate_tracks.py** — prepares multiple tracks for multi-track training.

## results

I couldn't get rl_driver.py working in time for the competition, so I raced rr_reactive.py instead. I got the RL working afterwards, in December 2026.

best solo lap on `track`, in simulation:

| driver | best lap |
|---|---|
| PPO, fastest checkpoint | 22.08s |
| rr_reactive.py, after a velocity bug fix | 29.36s |

the final driver is a different checkpoint, picked for its pace over 3 laps, plus the shield. it won 4 out of 4 simulated 60s races starting last on a 4-car grid, with no flips. the other cars were rr_reactive.py, rr_follow_the_gap.py and the original rr_reactive.py from before the fix. its best lap in traffic was 23.11s.

all of these numbers are from one track, `track`, so they don't show how it does on the others.
