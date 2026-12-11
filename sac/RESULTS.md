# PushT SAC results (in progress)

For a side-by-side comparison with earlier PPO/DAgger runs, see the [cross-method results table](../RESULTS_COMPARISON.md).

These experiments use the continuous-action PushT wrapper and the SAC implementation in this directory. PPO and DAgger files are left unchanged. Success is counted from the task wrapper's terminal success reward; the base environment's `is_success` field was not reliable for this wrapper.

## Best result so far

| Policy | Training | Held-out starts | Success | Mean coverage | Median goal distance |
|---|---:|---:|---:|---:|---:|
| SAC, goal-relative MLP, 4-frame stack, no expert data | 100k checkpoint | 300 | **99.0% (297/300)**; Wilson 95% CI [97.1%, 99.7%] | 0.843 | 12.96 px |
| SAC, same MLP, no expert data | 500k checkpoint | 300 | **100% (300/300)**; Wilson 95% CI [98.7%, 100%] | 0.848 | 12.90 px |
| SAC, goal-relative LSTM, 4-frame stack, no expert data | 100k checkpoint | same 300 starts | 93.7% (281/300); Wilson 95% CI [90.3%, 95.9%] | 0.838 | 13.18 px |
| SAC, goal-relative MLP, 4-frame stack, no expert data | 75k checkpoint | same 300 starts | 86.7% (260/300) | 0.812 | 13.38 px |
| SAC, goal-relative MLP, single frame, no expert data | 150k checkpoint | same 300 starts | **100% (300/300)**; Wilson 95% CI [98.7%, 100%] | 0.845 | 13.22 px |
| SAC, 100k MLP checkpoint | wider starts: 30-80 px, 15-60 deg | 100 | 56.0% (56/100); Wilson 95% CI [46.2%, 65.3%] | 0.647 | 14.24 px |
| SAC, final 500k expert-free MLP checkpoint | 300 wide starts | 300 | **80.7% (242/300)**; Wilson 95% CI [75.8%, 84.7%] | 0.757 | 13.56 px |
| SAC, same expert-free MLP after warm-start fine-tuning | 25k wide fine-tuning; 300 wide starts | 300 | **89.7% (269/300)**; Wilson 95% CI [85.7%, 92.6%] | 0.800 | 13.01 px |
| SAC, same expert-free MLP after warm-start fine-tuning | 75k wide fine-tuning; same 300 starts | 300 | **96.7% (290/300)**; Wilson 95% CI [94.0%, 98.2%] | 0.842 | 12.77 px |
| Same selected 75k warm-start checkpoint | 300 narrow starts | 300 | **99.7% (299/300)**; Wilson 95% CI [98.1%, 99.9%] | 0.847 | 13.00 px |
| SAC, final 150k warm-start checkpoint | Fresh wide starts, seeds 300000-300299 | 300 | **99.0% (297/300)**; Wilson 95% CI [97.1%, 99.7%] | 0.850 | 12.72 px |
| Same final 150k warm-start checkpoint | Fresh narrow starts, seeds 310000-310299 | 300 | **99.7% (299/300)**; Wilson 95% CI [98.1%, 99.9%] | 0.848 | 12.97 px |
| SAC wide-start scratch, no demos; selected 125k checkpoint | Fresh wide starts, seeds 300000-300299 | 300 | **85.3% (256/300)**; Wilson 95% CI [80.9%, 88.9%] | 0.789 | 12.03 px |
| Same selected scratch checkpoint | Fresh narrow starts, seeds 310000-310299 | 300 | **89.0% (267/300)**; Wilson 95% CI [85.0%, 92.1%] | 0.835 | 11.40 px |
| SAC, wide-trained 25% demo/RLPD MLP, 100k checkpoint | same 100 wide starts | 100 | **92.0% (92/100)**; Wilson 95% CI [85.0%, 95.9%] | 0.820 | 13.39 px |
| Wide-range no-demo RLPD-style MLP, 100k checkpoint | same 100 wide starts | 100 | **67.0% (67/100)**; Wilson 95% CI [57.3%, 75.4%] | 0.712 | 13.97 px |
| Same wide-trained demo/RLPD policy, 300k checkpoint | 300 wide starts | 300 | **100% (300/300)**; Wilson 95% CI [98.7%, 100%] | 0.852 | 12.73 px |
| SAC, wide-range MLP with auto entropy | same wide range | 25 at 50k steps | 4% (1/25); alpha fell to 0.0028 | 0.448 | 56.35 px |
| SAC, wide-range MLP with fixed alpha 0.05 | same wide range | 25 at 75k steps | 0% (0/25) | 0.398 | 54.09 px |
| SAC, wide-range MLP with fixed alpha 0.05 | same wide range | 25 at 100k steps | 4% (1/25) | 0.409 | 55.47 px |
| SAC, wide-range MLP with 25% demos, critic LayerNorm, 2 updates/step | same wide range | 25 at 25k steps | 8% (2/25) | 0.499 | 36.77 px |
| SAC, wide-range MLP, no demos, critic LayerNorm, 2 updates/step | same wide range | 25 at 25k steps | 4% (1/25) | 0.429 | 55.45 px |
| Same no-demo RLPD-style setup | same wide range | 25 at 50k steps | 12% (3/25) | 0.528 | 45.47 px |
| Same no-demo RLPD-style setup | same wide range | 25 at 75k steps | 24% (6/25) | 0.474 | 46.88 px |
| SAC, same no-demo RLPD settings, plus 0.1 action noise | same wide range | 25 at 25k steps | 0% (0/25) | 0.355 | 59.57 px |
| Same 0.1 action-noise setup | same wide range | 25 at 50k steps | 0% (0/25) | 0.344 | 65.62 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 50k steps | 52% (13/25) | 0.701 | 14.57 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 75k steps | 92% (23/25) | 0.801 | 12.79 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 100k steps | **100% (25/25)** | 0.848 | 12.99 px |
| SAC, single-frame RGB CNN, DrQ shifts, 25% demos | narrow starts | 25 at 50k steps | 0% (0/25) | 0.320 | 55.40 px |
| Same RGB CNN setup | narrow starts | 25 at 75k steps | 0% (0/25) | 0.452 | 45.60 px |
| Same RGB CNN setup | narrow starts | 25 at 100k steps | 0% (0/25) | 0.274 | 68.40 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 125k steps | **100% (25/25)** | 0.848 | 12.25 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 150k steps | **100% (25/25)** | 0.851 | 12.79 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 175k steps | **100% (25/25)** | 0.852 | 13.48 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 200k steps | **100% (25/25)** | 0.853 | 12.31 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 225k steps | **100% (25/25)** | 0.858 | 12.21 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 250k steps | 96% (24/25) | 0.848 | 13.52 px |
| Same wide-range demo/RLPD variant | same wide range | 25 at 275k steps | **100% (25/25)** | 0.844 | 13.36 px |
| Geometry teacher | wide starts: 30-80 px, 15-60 deg | 120 episodes | 35.8% (43/120) | — | — |
| SAC, same setup | checkpoint at 75k steps | 25 | 88% (22/25) | 0.828 | 12.79 px |
| SAC, single-frame state MLP, no demos | 25k checkpoint | same 25-start seed set as 4-frame MLP | 28% (7/25), versus 4% for 4-frame MLP | 0.648 | 30.41 px |
| Same single-frame state MLP | 50k checkpoint | same 25-start seed set as 4-frame MLP | **92% (23/25)**, versus 16% for 4-frame MLP | 0.837 | 13.03 px |
| Same single-frame state MLP | 75k checkpoint | same 25-start seed set as 4-frame MLP | **100% (25/25)**, versus 88% for 4-frame MLP | 0.867 | 11.65 px |
| Same single-frame state MLP | 100k checkpoint | same 25-start seed set as 4-frame MLP | **100% (25/25)** | 0.851 | 12.79 px |
| Same single-frame state MLP | 125k checkpoint | same 25-start seed set as 4-frame MLP | **100% (25/25)** | 0.844 | 13.01 px |
| SAC, same setup | checkpoint at 100k steps | 25 | **100% (25/25)** | 0.845 | 12.44 px |
| SAC, same setup | checkpoint at 125k steps | 25 | **100% (25/25)** | 0.842 | 13.00 px |
| SAC, same setup | checkpoint at 150k steps | 25 | **100% (25/25)** | 0.862 | 11.83 px |
| SAC, same setup | checkpoint at 200k steps | 25 | **100% (25/25)** | 0.855 | 12.16 px |
| SAC, same setup | checkpoint at 225k steps | 25 | **100% (25/25)** | 0.844 | 13.66 px |
| SAC, same setup | checkpoint at 250k steps | 25 | **100% (25/25)** | 0.850 | 13.14 px |
| SAC, same setup | checkpoint at 275k steps | 25 | **100% (25/25)** | 0.840 | 13.21 px |
| SAC, same setup | checkpoint at 375k steps | 25 | **100% (25/25)** | 0.853 | 12.73 px |
| SAC, same setup | checkpoint at 400k steps | 25 | **100% (25/25)** | 0.842 | 12.81 px |
| SAC, same setup | checkpoint at 450k steps | 25 | **100% (25/25)** | 0.851 | 12.45 px |
| SAC, same setup | checkpoint at 475k steps | 25 | **100% (25/25)** | 0.850 | 12.87 px |
| SAC, LSTM over 4 state frames | checkpoint at 100k steps | 25 | **100% (25/25)** | 0.856 | 12.12 px |
| SAC, LSTM over 4 state frames | checkpoint at 125k steps | 25 | 92% (23/25) | 0.841 | 13.32 px |
| SAC, LSTM over 4 state frames | checkpoint at 150k steps | 25 | 92% (23/25) | 0.833 | 12.88 px |
| SAC, LSTM over 4 state frames | checkpoint at 175k steps | 25 | **100% (25/25)** | 0.853 | 13.43 px |
| SAC, LSTM over 4 state frames | checkpoint at 200k steps | 25 | **100% (25/25)** | 0.845 | 13.35 px |
| SAC with 50% expert replay | best checkpoint by 50k steps | 300 | 79.7% (239/300) | 0.787 | 13.26 px |
| DAgger reference | existing checkpoint | same 300 starts | 56.3% (169/300) | — | — |
| SAC, LSTM over 4 state frames | checkpoint at 75k steps | 25 | 60% (15/25) | 0.720 | 14.58 px |

The final 500k MLP, LSTM100k, and DAgger evaluations use identical 300 narrow initial conditions. The MLP succeeded on all 300; DAgger succeeded on 169 and the LSTM on 281. Paired differences are +43.7 points versus DAgger (approximate 95% interval: +38.0 to +49.3) and +6.3 points versus the LSTM (+3.6 to +9.1). On the same 300 wide starts, the 500k expert-free narrow-trained MLP succeeded on 242 (80.7%); the 25k warm-start checkpoint reached 269 (89.7%), and the selected 75k checkpoint reached 290 (96.7%). Paired counts for the 500k base versus the 75k checkpoint were both=238, fine-tune-only=52, base-only=4, neither=6, a +16-point gain. On a fresh wide set, the selected 75k checkpoint scored 293/300 and the final 150k checkpoint scored 297/300 (paired both=291, final-only=6, 75k-only=2, neither=1). On a fresh narrow set, both scored 299/300 (paired both=298, one unique success each). The matched scratch run from random initialization reached 20/25 at 125k, then 18/25 at 150k; at the final 150k check warm-start scored 25/25 on the same 25 seeds (paired both=18, warm-only=7, scratch-only=0). Its selected 125k checkpoint scored 256/300 wide and 267/300 narrow on the fresh 300-start sets, compared with 297/300 and 299/300 for the warm-start final checkpoint. Paired counts: wide both=253, warm-only=44, scratch-only=3, neither=0; narrow both=266, warm-only=33, scratch-only=1, neither=0. The wide-trained demo/RLPD policy succeeded on all 300. The expert-free base, warm-start, and scratch evaluations are saved in their respective run directories. For a matched 100k wide-training comparison on the same 100 starts, demo/RLPD scored 92/100 and no-demo RLPD scored 67/100. Paired counts were both=62, demo-only=30, no-demo-only=5, neither=3 (25-point paired difference). Their evaluation records are saved in each run directory.

The 25-start checkpoint evaluations are noisy; prefer the 300-start estimate. Both the 500k four-frame MLP and 150k single-frame MLP reach 100% on the held-out narrow reset distribution. The single-frame result is saved in `experiments/sac_state_stack1_seed76_v2/eval_150k_seed120000_300.json`; the final policy and all checkpoints are preserved in that run directory.

Expert-free policy sample videos, including successes and wider-start failures, are indexed in [`visualizations/no_expert_samples/README.md`](visualizations/no_expert_samples/README.md).

## Run status (earlier snapshot)

This table predates the native-start phase below and is retained as a record of the earlier SAC experiments.

| Run | Setup | Latest status at this snapshot |
|---|---|---|
| `sac_state_stack4_seed76_v2` | 500k steps, 4-frame MLP, no demos | Complete; final checkpoint scores 100% on 300 starts; scheduled checks remain 100% from 75k to 500k |
| `sac_state_stack4_demo_replay_seed76` | 500k steps, 4-frame MLP, 50% teacher replay | Process stopped at 68k; best 300-start evaluation so far is 79.7% at the 50k checkpoint; no resume support in the trainer |
| `sac_state_lstm_stack4_seed76` | 200k steps, LSTM over four-frame state history | Complete; evals varied from 60% to 100%; snapshots through 200k preserved |
| `sac_state_stack1_seed76` | 150k steps, single-frame MLP | Process stopped at 13.7k before its first evaluation |
| `sac_state_stack1_seed76_v2` | 150k steps, single-frame MLP, no demos | Complete; final checkpoint scores 300/300 on the held-out narrow starts |
| `sac_state_stack4_wide_seed86` | 4-frame MLP, automatic entropy, wide starts | Stopped at 52k after 4% success at 50k; low entropy weight suggests weak exploration |
| `sac_state_stack4_wide_fixedalpha005_seed86` | 4-frame MLP, fixed alpha 0.05, wide starts | Stopped at 100k after only 1/25 success; checkpoint preserved |
| `sac_state_stack4_wide_demo_rlpd_seed86` | 300k steps, 25% wide-range teacher replay, critic LayerNorm, 2 updates per step | Complete; 300k checkpoint scores 300/300 on held-out wide starts |
| `sac_state_stack4_wide_rlpd_nodemo_seed87` | wide-range steps, no demonstrations, critic LayerNorm, 2 updates per step | Stopped at 100k; 100k checkpoint scored 67/100 on the wide held-out set |
| `sac_state_stack4_wide_rlpd_noise10_seed87` | wide-range no-demo RLPD-style setup plus 0.1 action noise | Stopped after 50k; 50k eval was 0/25, mean coverage 0.344 |
| `sac_state_stack4_wide_warmstart_nodemo_seed88` | 150k wide fine-tuning steps initialized from the 500k narrow expert-free policy | Complete; 75k checkpoint scored 293/300 on fresh wide starts; 150k checkpoint scored 297/300; both scored 299/300 on fresh narrow starts |
| `sac_state_stack4_wide_scratch_nodemo_seed88` | 150k wide-start SAC, matched to warm-start recipe with random initialization and no demonstrations | Complete; selected 125k checkpoint scored 256/300 wide and 267/300 narrow on fresh seeds; final scheduled check was 18/25 versus warm-start 25/25 on the same seeds |
| `sac_cnn_stack1_demo25_seed76_v2` | 100k steps, single-frame RGB CNN, DrQ shifts, 25% narrow-range demos | Complete; 0/25 success at 100k and coverage 0.274; snapshots preserved |
| Pixel/CNN variants | RGB input, DrQ-style shifts | Smoke test passed; earlier attempts stopped under memory pressure; the new reduced-batch run is active (25k eval: 0/25) |
| Action-noise ablation | 4-frame MLP with added Gaussian action noise | Stopped near 7k steps to reduce memory/compute contention; no useful evaluation |
| `sac_state_stack4_natural_warmstart_h900_seed90` | direct native-start SAC fine-tuning, 900-physics-step horizon | Stopped at 25k after 8/50 native successes; checkpoint preserved |
| `sac_state_stack4_native_curriculum_h900_seed91` | no-demo staged curriculum, 150k decisions, 900-physics-step horizon | Complete; final checkpoint scores 295/300 on two fresh native-start sets; selected as current best |
| `sac_state_stack4_native_her4_h900_seed92` | HER4 fine-tune from the selected curriculum checkpoint | Stopped at 50k; matched baseline success on one 300-start set and was 294/300 vs 295/300 on a second; no measured success improvement |

The narrow-range 120-episode geometry-teacher collection has 50% success; the new wide-range collection has 35.8%. The fixed narrow datasets are `experiments/sac_shared/expert_state_stack4_120_fixed.npz` and `expert_pixels_stack2_120_fixed.npz`; the wide state dataset is `experiments/sac_shared/expert_state_stack4_wide_120_seed86.npz`. Earlier files with a faulty success label are not used for training or comparisons.

## Native randomized starts and longer episodes (2026-11-30)

The native reset samples the pusher across `[50,450)²`, the block center across `[100,400)²`, and block angle uniformly across `[-π,π]`. The local block is a rectangle with 180° rotational symmetry. This differs from the earlier “wide” ring (30–80 px from the goal and 15–60° angle error). See the detailed audit at [`experiments/native_start_horizon_audit/README.md`](experiments/native_start_horizon_audit/README.md).

The old wide-start expert-free checkpoint scored 50/100 on 100 native starts with either 300 or 900 physics steps per episode; the 900-step run gave the same outcomes and 50 failures timed out. This checkpoint needs learned adaptation, not just more time. Direct native fine-tuning dropped to 8/50 at 25k steps. A staged reset mixture avoided that early collapse: the curriculum run scored 23/50 at 25k, 35/50 at 50k, 46/50 at 75k, 38/50 at 100k, and 50/50 at both 125k and 150k. Its last 30k policy decisions used only native starts. These are 50-start checks, so the same-seed 300-start comparison is more informative: the 125k checkpoint scored 288/300 (96.0%, Wilson 95% interval 93.1–97.7%), and the final 150k checkpoint scored **295/300 (98.3%, interval 96.2–99.3%)**. The final checkpoint is saved as `experiments/sac_state_stack4_native_curriculum_h900_seed91/best_native_300_eval.pt`; both ran on the same seed set, with 10 final-only and 3 125k-only successes.

These native-start results use no expert demonstrations; the curriculum run warm-started from the earlier expert-free SAC policy. A four-goal-per-transition HER fine-tune from the 98.3% checkpoint was tested for 50k steps. HER replay reconstructs goal-relative observations across the entire frame stack and recalculates shaped progress rewards and terminal flags for relabeled goals, while preserving goal-independent reward terms. It matched the curriculum policy at 295/300 on the first common seed set. On a second fresh 300-start set, the curriculum policy scored 295/300 (98.3%; 96.2–99.3% Wilson interval) and HER scored 294/300 (98.0%; 95.7–99.1%); paired counts were curriculum-only=6, HER-only=5, both=289, neither=0. HER's slightly higher coverage did not translate into more successes, so the curriculum checkpoint remains selected. Full HER results are in [`experiments/sac_state_stack4_native_her4_h900_seed92/`](experiments/sac_state_stack4_native_her4_h900_seed92/).

## Earlier roadmap (historical snapshot)

The following recommendations predate the native-start experiments above and are kept here as historical context; they are not active training runs.

1. Continue the no-demo and LSTM runs to their scheduled evaluations; restart the demo and single-frame variants in fresh run directories when memory permits. The demo and single-frame processes stopped before useful matched-budget comparisons.
2. When a training slot frees up, retry a resource-limited pixel/CNN run and compare DrQ-style random shifts with the same pixel setup without augmentation.
3. Evaluate the ongoing wide-range demo/RLPD-inspired run against the auto-entropy and fixed-alpha no-demo baselines.
4. Test pixel-plus-state fusion, since RGB-only SAC failed despite demonstrations; rerun the single-frame state comparison when a slot frees. Then consider a multimodal action distribution. Pushing can require switching contact faces; this remains a motivated hypothesis.

## Research references

- Haarnoja et al., [Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905).
- Ball et al., [Efficient Online Reinforcement Learning with Offline Data (RLPD)](https://arxiv.org/abs/2302.02948). The demo replay, critic normalization, and update-ratio ideas are supported on other benchmarks, not PushT.
- Yarats et al., [Image Augmentation Is All You Need (DrQ)](https://openreview.net/pdf?id=GY6-6sTvGaf). The paper motivates the CNN shift augmentation; it is not a PushT SAC result.
- Ferrandis et al., [Learning to Push by Pushing: Learning to Push from Experience](https://arxiv.org/abs/2308.02459). Their planar-pushing study motivates comparing Gaussian and categorical/multimodal exploration, but uses a different simulator and PPO for its categorical result.
- Cong et al., [Learning-Based Robotic Pushing With Visual and Proprioceptive Feedback](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2022.829437/full). This supports testing fused image and state input for planar pushing, but is not a direct PushT evaluation.
- [gym-pusht benchmark README](https://github.com/huggingface/gym-pusht/blob/main/README.md) describes the state observation, goal coverage reward, and 95% coverage success threshold.

## PPO comparison on the native task (2026-11-30)

A new continuous-action PPO trainer reuses the SAC environment factory, so the
observation, progress reward, action repeat, velocity scaling, and 900-physics-
step horizon are the same. The best and final pure-PPO checkpoints each scored
0/300 on both seed sets 600000-600299 and 700000-700299; the selected SAC
checkpoint scored 295/300 on each. On each set, paired counts were both=0,
SAC-only=295, PPO-only=0, neither=5. PPO's best validation checkpoint was at
126,976 decisions (1/50); its final checkpoint was at 500,000 (0/50). The PPO
run started from random weights, while the selected SAC policy was warm-started
from earlier expert-free SAC training, so initialization history differs.

The trainer also tested a minimum action-std of 0.30 (0/50 native at 100k) and
an LSTM encoder over the four stacked observations (0/50 native at 51k); neither
improved early results. An earlier PPO run used an invalid curriculum angle
unit and is excluded. See the complete [PPO run notes](../ppo/experiments/ppo_state_stack4_staged_native_h900_seed94/README.md),
[paired episodes](../ppo/experiments/ppo_state_stack4_staged_native_h900_seed94/paired_native_comparison.json),
and the [cross-method table](../RESULTS_COMPARISON.md).

### SAC actor initialized PPO fine-tune

To separate initialization from the PPO update rule, a follow-up copied the
selected native SAC actor into the continuous PPO policy and trained it for
150k decisions with the same environment and reward. The deterministic action
outputs matched exactly at initialization. On 300 native starts, the initial
actor and SAC both scored 295/300 on each of two fixed seed sets. After PPO
updates, it scored 295/300 on seeds 600000-600299 and 292/300 on seeds
700000-700299. This retained most of SAC's performance, though it did not
improve on SAC and the second set had four regressions against one PPO-only
success. Full settings, paired counts, and evaluation files are in the
[PPO fine-tune run directory](../ppo/experiments/ppo_sac_actor_warmstart_native_h900_seed97/README.md).

### PPO action-output variants trained from scratch

Follow-on PPO runs changed the action distribution without using a SAC actor
or expert demonstrations. A five-bin factorized categorical head scored
0/300 on both native seed groups; a joint 25-command categorical head peaked
at 1/50 and finished at 0/50. A five-component Gaussian mixture also peaked
at 1/50 and finished at 0/50. The best from-scratch output was a continuous
Gaussian with state-dependent variance: its selected 100,352-step checkpoint
scored 23/300 and 22/300 on the two held-out groups, versus 0/300 for the
earlier global-variance continuous PPO. A 150k all-native PPO continuation
reduced those scores to 12/300 and 8/300, so the staged checkpoint remains
selected. These variants improved scratch PPO somewhat but remain far below
the 295/300 SAC result. See the [action-output experiment notes](../ppo/experiments/ppo_action_outputs_native/README.md)
and the [paired comparisons](../ppo/experiments/ppo_action_outputs_native/paired_action_output_comparison.json).
