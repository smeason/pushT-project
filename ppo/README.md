# PushT PPO

This folder contains the PPO trainers, evaluators, saved runs, and visualizations.
Shared environment and reward code remains in the parent `pushT` folder; SAC
code remains in `pushT/sac`.

The shared `world` observation contains eight normalized values in this order:
agent x/y, block x/y/angle, and goal x/y/angle. Use `world_v1` only to load or
reproduce older five-value world-state policies. The goal-relative observation
modes are unchanged.

## Layout

- `ppo_lstm.py`, `train_lstm_experiment.py`, and `evaluate_lstm.py` contain the
  recurrent PPO workflow.
- `ppo_native.py` and the `ppo_*_native.py` variants contain SAC-matched PPO
  implementations with continuous, categorical, and mixture actions.
- `experiments/` contains PPO, behavior-cloning, and DAgger runs, including
  checkpoints, evaluation records, and run notes.
- `checkpoints/` contains the original PPO MLP checkpoints.
- `visualizations/` contains rollout GIFs and archived image results.
- `reference_current_2026-11-29/` preserves the earlier scripts and checksums.

Run commands from `pushT` so run paths are easy to locate. For example:

```powershell
python ppo/train_lstm_experiment.py --run-dir ppo/experiments/my_run
python ppo/evaluate_lstm.py ppo/experiments/my_run/best.pt --episodes 20
```

## Recording mouse demonstrations

From the `pushT` directory, run:

```powershell
python record_human_demos.py --episodes 20
```

A window opens with the board and a red crosshair. Move the mouse to steer the
pusher toward the crosshair. The crosshair is placed on the pusher after each
reset, and the first action is zero velocity. The simulation uses four physics
steps per mouse decision by default, matching the PPO and SAC setups.

- `N`: keep the current episode and reset.
- `R`: discard the current episode and reset.
- `P`: pause or resume.
- `S`: save completed episodes so far.
- `Q` or `Esc`: save the current episode and quit.

Each session gets a timestamped directory under `ppo/experiments/` unless you
pass `--output-dir`. The recorder writes `human_demos_ppo.npz` (8D observations
and 25-way joint action labels), `human_demos_sac.npz` (continuous actions and
4-frame stacked observations), and `manifest.json`.

To behavior-clone PPO from a recorded session, substitute its folder below:

```powershell
python ppo/pretrain_lstm_bc.py --dataset ppo/experiments/human_mouse_demos_YYYYMMDD_HHMMSS/human_demos_ppo.npz --run-dir ppo/experiments/bc_from_mouse
```

To use the same session as SAC demonstration replay:

```powershell
python sac/train_sac.py --run-dir sac/experiments/sac_from_mouse --demo-file ppo/experiments/human_mouse_demos_YYYYMMDD_HHMMSS/human_demos_sac.npz --demo-ratio 0.25
```

The state-dependent Gaussian PPO trainer accepts `--observation-mode world`.
This gives it four stacked eight-value world observations (32 inputs to its
MLP), including the goal pose and excluding the push-point observation. The
push-point reward is also disabled by default. For example, to match the
previous state-dependent PPO run's main settings while using world state:

```powershell
python ppo/ppo_state_dependent_native.py --run-dir ppo/experiments/ppo_state_dependent_world_perimeter_mlp4_h256 --seed 100 --observation-mode world --agent-start-mode block_perimeter --agent-start-clearance 5 --architecture mlp --frame-stack 4 --hidden-dim 256 --num-envs 4 --rollout-steps 512 --minibatch-size 256 --update-epochs 10 --total-steps 250000 --max-episode-steps 900 --staged-curriculum --initial-std 0.5 --entropy-coef 0.01 --eval-episodes 50 --trajectory-interval 10000
```

`block_perimeter` samples uniformly along the exposed polygon edges, then places
the pusher center one pusher radius plus the requested clearance outside the
edge. This changes only the agent's start; block and goal starts keep the
configured curriculum. The default PPO batch is 4 environments × 512 decisions
= 2,048 transitions per update. A minibatch of 256 gives 8 minibatches per
epoch; 10 epochs means each rollout is reused for 80 optimizer minibatches.
Those are reasonable starting values, so keep them fixed for this start-state
comparison.

The default extra pusher clearance is 5 pixels. For a success-gated narrow to
wide comparison, add `--success-gated-curriculum`. It starts with a 5 px gap and
narrow block starts (up to 50 px from goal and 30 degrees). After evaluation
reaches 70% success, it widens block starts to 80 px and 60 degrees and raises
the pusher gap to 10 px. At 70% success on that stage, it switches to native
block starts and a 15 px pusher gap. The `mlp` and `lstm` architectures use the
same world observations, continuous actions, and PPO update settings; the LSTM
reads the same four-frame history as a sequence.

That trainer saves deterministic trajectory images under the run's
`trajectories/` directory every 10,000 decisions by default. Each image shows
the pusher path, block center-of-mass path, final pusher, and periodic block
poses. Set `--trajectory-interval 0` to disable them or change their block-pose
density with `--trajectory-snapshot-interval`.

The full comparison table across PPO and SAC is in [RESULTS_COMPARISON.md](../RESULTS_COMPARISON.md).
