# PushT SAC experiments

This directory is an independent SAC track. It imports the existing PushT
reward, continuous velocity wrapper, geometry observation, and scripted teacher
without changing the PPO/DAgger checkpoints or training code.

`train_sac.py` supports continuous tanh-Gaussian SAC with automatic entropy
tuning, random-action warmup, goal-relative state or rendered RGB input, frame
stacks, an LSTM over a fixed state-history window, optional critic LayerNorm,
and optional teacher transitions mixed into replay. Pixel input uses a CNN.
Demonstrations are collected as continuous actions from the existing geometry
teacher and mixed with online experience at a configurable ratio.

## Reward

SAC sets `reward_mode="progress"`. At each physics step the task reward is

```text
r = gamma * Phi(next_state) - Phi(state)
    + contact_bonus + success_bonus_if_done + time_penalty

Phi = -(8 * block_goal_distance / 512
        + 2 * symmetry_aware_angle_error / (pi / symmetry_order)
        + optional 2 * agent_to_desired_push_point_distance / 512)
```

Push-point reward shaping and the explicit push-point state feature are separate
settings. The reward term is off by default and can be enabled with
`--push-point-reward true` (or `--push_point true`). Omit the vector from state
observations with `--push-point-observation false`; the option accepts either
`true` or `false` and defaults to `true`. HER uses the same settings
when rebuilding relabeled observations and rewards. Turning off the observation
changes the network input shape, so start that ablation from random weights.

The defaults are `gamma=0.99`, a `0.1` bonus for each new contact (halved for
each later contact in the episode), `+20` for success, and `-0.02` per physics
step. Success requires block-goal distance under 15 px and symmetry-aware angle
error under 10 degrees. The velocity wrapper adds `-0.05` for an exactly zero
command, and the smoothness wrapper adds `-0.02 * ||action - previous_action||`
(zero on the first action). Each policy action is held for up to four physics
steps; SAC receives their `0.99`-discounted reward sum. These terms are
implemented in [`env_setup.py`](../env_setup.py).

Example state run:

```powershell
& 'C:\Users\samso\miniconda3\envs\pusht-clean\python.exe' train_sac.py `
  --run-dir experiments/sac_state_stack4 --total-steps 500000 --frame-stack 4
```

Example with online teacher data:

```powershell
& 'C:\Users\samso\miniconda3\envs\pusht-clean\python.exe' train_sac.py `
  --run-dir experiments/sac_state_demo --total-steps 500000 --frame-stack 4 `
  --demo-episodes 120 --demo-ratio 0.5
```

An LSTM state-history encoder can be selected with `--architecture lstm`. For a
pixel/CNN run use `--observation pixels`; pixel replay defaults to a smaller
capacity, and `--replay-capacity` can reduce its memory use further.

`--total-steps` counts policy decisions. `--max-episode-steps` counts physics
frames inside the environment's TimeLimit; with four-frame action repeat, 900
physics frames allow up to about 225 policy decisions per episode. Runs save
their configuration, episode metrics, held-out evaluation summaries, and
`latest.pt`/`best.pt` checkpoints.

Training periodically saves a deterministic rollout image under
`<run-dir>/trajectories/` (every 25,000 decisions by default). The image shows
the pusher path, a pusher overlay at the final position, the block
center-of-mass path, and gray block poses at regular intervals. The pusher path
uses a black dot for each policy decision. Each overlaid
block uses the original LightSlateGray color at 40% opacity, and the block
goal has a dark green border. The default snapshot interval is 10 policy
decisions; with the default
four-step action repeat and 10 Hz base control rate, that spans about 4
seconds. Set it with
`--trajectory-snapshot-interval 3` for snapshots about every 1.2 seconds, or
`--trajectory-snapshot-interval 25` for a sparser view. The visualization
rollout starts with a zero-velocity command, placing the red action-target
crosshair at the agent's reset position. Paths and block poses use the same
512-unit board coordinates as the rendered scene. The solid block is omitted
from the background so every shown block pose is translucent. This extra
rollout does not enter replay or evaluation metrics. Training images are
written at the first evaluation on or after each trajectory interval. Change
the save interval
with `--trajectory-interval 50000`, or set it to `0` to disable training
trajectory images.

To render a trajectory from an existing checkpoint, use
`evaluate_sac.py --trajectory-image path/to/trajectory.jpg` (add
`--episodes 1` to keep the regular evaluation short). The evaluator still
reports success and return from its ordinary episodes; the separate
visualization rollout includes the initial zero-velocity command. Animated
checkpoint rollouts are available with `--gif-dir`.

Plot the training and evaluation curves with:

```powershell
python plot_learning_curve.py experiments/sac_state_stack4
```

The image is saved as `<run-dir>/learning_curve.png`. It shows raw and
50-episode-smoothed training returns, evaluation mean return, and training and
evaluation success rates. Change the smoothing window with `--window 100`.

For the exact base PushT randomized reset, use `--natural-starts`. The local
rectangular environment then samples the pusher and block across the board and
the block angle across its full range, without the earlier distance/angle
filter. `--curriculum` ramps from configured distance/angle starts toward this
native distribution during training. `--her-k 4` adds four future-achieved-goal
transitions per online transition for state observations; HER rebuilds the
goal-relative frame stack and relabels shaped rewards. See
[`experiments/native_start_horizon_audit/README.md`](experiments/native_start_horizon_audit/README.md)
for the native-start results and the tested HER comparison.

For a success-gated narrow-to-wide curriculum, use `--success-gated-curriculum`
with the `--wide-*` options and `--stage-success-threshold`. Each evaluation
uses the same seed range when `--fixed-eval-seed` is set. Once the narrow
threshold is reached, the trainer saves `pre_wide_narrow.pt` before changing
the training starts. That checkpoint includes the replay buffer and optimizer
states. A full `latest_resume.pt` is also saved at each evaluation. Resume one
with `--resume-checkpoint path\to\latest_resume.pt`; add `--force-narrow` to
continue on narrow starts. If the threshold is not reached, the run saves
`final_narrow_resume.pt` at its step limit.

Primary references informing the implementation:

- Haarnoja et al., [Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905).
- Ball et al., [Efficient Online Reinforcement Learning with Offline Data](https://proceedings.mlr.press/v202/ball23a.html) (RLPD).
- Kostrikov et al., [Image Augmentation Is All You Need](https://openreview.net/pdf?id=GY6-6sTvGaf) (DrQ random shifts for pixel SAC).
- Andrychowicz et al., [Hindsight Experience Replay](https://proceedings.neurips.cc/paper_files/paper/2017/hash/453fadbd8a1a3af50a9df4df899537b5-Abstract.html).
