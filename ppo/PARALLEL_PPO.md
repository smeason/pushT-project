# Parallel continuous PPO

These trainers are separate copies of the original continuous PPO trainers.
Each uses one subprocess per environment and sends all actions before collecting
the results. Policy inference, updates, evaluation, trajectory images, and
checkpoints remain in the main process. The originals remain unchanged.

- `ppo_native_parallel.py`: continuous Gaussian PPO with a global learned
  standard deviation. It also accepts `--observation-mode world` for a
  single-frame comparison; its default remains goal-relative observations.
- `ppo_state_dependent_native_parallel.py`: Gaussian PPO whose standard
  deviation depends on the observation. It supports `--observation-mode world`
  (pusher position, block pose, and goal pose), and `world_block_sincos`
  (pusher and block positions plus cosine/sine block angle, without goal pose).

Run from the `pushT` directory using the existing `pusht` Conda environment. For
example, to train the state-dependent policy on a single frame of world state:

```powershell
conda run --no-capture-output -n pusht python -B ppo/ppo_state_dependent_native_parallel.py --run-dir ppo/experiments/my_parallel_run --total-steps 10000000 --num-envs 4 --frame-stack 1 --observation-mode world --trajectory-interval 0 --eval-interval 100000 --eval-episodes 25
```

For regular continuous PPO, use `ppo/ppo_native_parallel.py` instead, omitting
`--trajectory-interval`, which that trainer does not accept. Both trainers accept
the arguments of their original counterparts; the regular parallel version also
accepts `--observation-mode`.
Changing evaluation frequency can affect checkpoint selection and, for a
success-gated curriculum, when the curriculum advances.

For success-gated training, `--max-curriculum-stage 1` advances from narrow to
wide resets and remains there. Stage-specific checkpoints are saved as
`best_stage0.pt` and `best_stage1.pt`; `best.pt` tracks the best evaluation at
the most recently reached stage, since scores at different stages are not
directly comparable.

Compare the logged `fps` from short runs with identical settings before starting
a long run. Subprocess communication, per-worker memory, and startup overhead
can make parallel execution slower; increasing `--num-envs` also changes the
rollout batch size unless `--rollout-steps` is adjusted. The logged `fps`
includes scheduled evaluations but excludes worker startup and final evaluation.

The state-dependent trainer accepts `--device cpu`, `--device cuda`, or
`--device auto`. A checkpoint can be continued with a different number of
workers by supplying `--allow-num-envs-override`; the run records this change
in `config.json`. Changing the worker count changes the PPO batch size when
rollout length is unchanged, so it is not an identical training continuation.

On this machine, a 16,384-decision state-dependent PPO trial using four
environments, one frame of world state, a 200-unit MLP, 10 update epochs,
one scheduled evaluation episode, and no trajectory images measured 271 fps
for the original trainer and 573 fps for the subprocess trainer. This is one
short benchmark, not a guarantee of long-run speed or learning performance.

To check that worker rollouts and changed reset settings match the original
environments, run:

```powershell
conda run --no-capture-output -n pusht python -B ppo/test_parallel_envs.py
```
