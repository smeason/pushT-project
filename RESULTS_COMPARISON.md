# PushT policy results comparison

This snapshot combines the earlier PPO/behavior-cloning/DAgger work with the
new SAC experiments. Narrow starts use block-to-goal distances of 30-50 px and
angle errors of 15-30 degrees. Wide starts use 30-80 px and 15-60 degrees. Success and
coverage are taken from each run's saved evaluator output; older runs use
different seed sets and some use different wrapper versions, so the rows below
are not all direct comparisons.

## Main results

| Policy | Expert data | Evaluation starts | Success | Training budget / notes |
|---|---|---|---:|---|
| Original PPO-LSTM baseline | None | Narrow seeds 80000-80299 | 1/300 (0.3%) | Older checkpoint; training budget/config unavailable. Mean coverage 0.551. [Evaluation](ppo/experiments/baselines/baseline_ppo_lstm_2_seed80000_300.json) |
| DAgger, joint 5-bin policy, round 4 | Geometry teacher | Narrow, four held-out seed groups | 585/1000 (58.5%) | Mean coverage 0.739. Individual groups ranged from 55.0% to 61.3%. [PPO/DAgger results](ppo/experiments/RESULTS.md) |
| DAgger round 4 trained on wide resets | Geometry teacher | Narrow seeds 80000-80299; wide seeds 90000-90099 | 179/300 narrow; 40/100 wide | 300 additional episodes over 40 epochs, initialized from round 3. Narrow-reset DAgger scored 178/300 narrow and 48/100 on the same wide seeds. [Run config](ppo/experiments/dagger_wide_reset_joint_round4/run_config.json), [wide eval](ppo/experiments/dagger_wide_reset_joint_round4/eval_wide_seed90000_100.json) |
| DAgger round 4 | Geometry teacher | Wide, seeds 70000-70099 and 90000-90099 | 42/100 and 48/100 | A narrow-trained DAgger policy generalized less well to wider starts. [70000 eval](ppo/experiments/dagger_wide_clearance_joint_round4/eval_wide_seed70000_100.json), [90000 eval](ppo/experiments/dagger_wide_clearance_joint_round4/eval_wide_seed90000_100.json) |
| PPO fine-tuned from DAgger, KL penalty 1.0 | DAgger initialization | Same 700 starts as DAgger reference | 397/700 (56.7%) vs DAgger 401/700 (57.3%) | 50 updates x 32 collected episodes. Fine-tuning retained performance but did not improve it consistently. [PPO/DAgger results](ppo/experiments/RESULTS.md) |
| SAC state MLP, 4-frame stack | None | Narrow, seeds 120000-120299 | 300/300 (100%) | 500k steps. On 300 wide starts it scored 242/300 (80.7%). [Narrow eval](sac/experiments/sac_state_stack4_seed76_v2/eval_500k_seed120000_300.json), [wide eval](sac/experiments/sac_state_stack4_seed76_v2/eval_wide_500k_seed70000_300.json) |
| SAC state MLP, single frame | None | Narrow, seeds 120000-120299 | 300/300 (100%) | 150k steps; reached the same narrow success rate with fewer training steps. [Evaluation](sac/experiments/sac_state_stack1_seed76_v2/eval_150k_seed120000_300.json) |
| SAC state LSTM over four frames | None | Narrow, seeds 120000-120299 | 281/300 (93.7%) | 100k checkpoint. [Evaluation](sac/experiments/sac_state_lstm_stack4_seed76/eval_100k_seed120000_300.json) |
| SAC single-frame RGB CNN with DrQ shifts | 25% demonstrations | Narrow, scheduled 25-start check | 0/25 at 100k | Pixel-only CNN did not learn this setup. See [SAC results](sac/RESULTS.md). |
| SAC state MLP, wide-range RLPD-style training | None | Wide, seeds 70000-70099 | 67/100 (67.0%) | 100k; LayerNorm critics and two updates per step. [Evaluation](sac/experiments/sac_state_stack4_wide_rlpd_nodemo_seed87/eval_wide_100k_seed70000_100.json) |
| SAC state MLP, wide-range RLPD-style training | 25% geometry-teacher replay | Same 100 wide starts | 92/100 (92.0%) | 100k. [Evaluation](sac/experiments/sac_state_stack4_wide_demo_rlpd_seed86/eval_wide_100k_seed70000_100.json) |
| SAC state MLP, wide-range RLPD-style training | 25% geometry-teacher replay | Wide, seeds 70000-70299 | 300/300 (100%) | 300k. [Evaluation](sac/experiments/sac_state_stack4_wide_demo_rlpd_seed86/eval_wide_300k_seed70000_300.json) |
| SAC state MLP, warm-started from narrow expert-free checkpoint | None | Wide seeds 300000-300299; narrow 310000-310299 | **Final 150k: 297/300 wide (99.0%); 299/300 narrow (99.7%)** | Selected 75k checkpoint scored 293/300 wide and 299/300 narrow on the same fresh seeds; final checkpoint was +4 wide successes with 6 wins vs 2 regressions, and tied on narrow (298 both, one unique success each). [Final wide](sac/experiments/sac_state_stack4_wide_warmstart_nodemo_seed88/eval_wide_150k_seed300000_300.json), [final narrow](sac/experiments/sac_state_stack4_wide_warmstart_nodemo_seed88/eval_narrow_150k_seed310000_300.json) |
| SAC state MLP, wide-start scratch, matched to warm-start recipe | None | Fresh wide seeds 300000-300299; fresh narrow seeds 310000-310299 | Selected 125k: 256/300 wide (85.3%); 267/300 narrow (89.0%). Final 150k scheduled check: 18/25. | Warm-start final scored 297/300 wide and 299/300 narrow on the same fresh seeds; paired wide: both 253, warm-only 44, scratch-only 3; narrow: both 266, warm-only 33, scratch-only 1. At 150k on the same scheduled 25 seeds, warm-start was 25/25 and scratch 18/25 (both 18, warm-only 7). Scratch config matched warm-start except `init_checkpoint` was null. [Scratch wide](sac/experiments/sac_state_stack4_wide_scratch_nodemo_seed88/eval_wide_best_seed300000_300.json), [scratch narrow](sac/experiments/sac_state_stack4_wide_scratch_nodemo_seed88/eval_narrow_best_seed310000_300.json) |
| SAC state MLP, native-start curriculum | None; warm-started from earlier expert-free SAC | Native PushT resets, seeds 600000-600299 and 700000-700299 | **295/300 (98.3%) on both sets** | 150k decisions, 900-physics-step horizon. The native reset samples pusher/block across the board and full block angle; 30k final decisions train on 100% native starts. [Run and evaluations](sac/experiments/sac_state_stack4_native_curriculum_h900_seed91/), [distribution/horizon audit](sac/experiments/native_start_horizon_audit/README.md) |
| PPO continuous Gaussian, goal-relative MLP, four-frame stack | None | Native PushT resets, same seeds 600000-600299 and 700000-700299 | **Best 0/300 and final 0/300 on both sets** | 500k decisions from scratch; SAC-matched observation, progress reward, action repeat 4, and 900-physics-step horizon. Best validation checkpoint was step 126,976; final was step 500,000. [Run notes](ppo/experiments/ppo_state_stack4_staged_native_h900_seed94/README.md), [paired results](ppo/experiments/ppo_state_stack4_staged_native_h900_seed94/paired_native_comparison.json) |
| PPO continuous Gaussian initialized from the native SAC actor | None | Native seeds 600000-600299 and 700000-700299 | **295/300 and 292/300 after 150k PPO updates** | The copied step-0 actor exactly matched SAC actions and scored 295/300 on both sets. PPO updates retained the first set and lost 3 successes on the second. [Run notes and evaluations](ppo/experiments/ppo_sac_actor_warmstart_native_h900_seed97/README.md) |
| PPO factorized categorical, five bins per axis | None | Native seeds 600000-600299 and 700000-700299 | **0/300 on both sets** | 250k from scratch; best scheduled check was 1/50. [Run notes](ppo/experiments/ppo_factorized_bins5_native_h900_seed98/README.md) |
| PPO joint categorical, 25 x/y commands | None | Native scheduled checks | **Best 1/50; final 0/50** | 250k from scratch; entropy coefficient 0.03 delayed but did not prevent collapse. [Run notes](ppo/experiments/ppo_joint_grid25_native_h900_seed99/README.md) |
| PPO five-component Gaussian mixture | None | Native scheduled checks | **Best 1/50; final 0/50** | 250k from scratch; state-conditioned mixture weights, means, and standard deviations. Not advanced to 300-start evaluation. [Run notes](ppo/experiments/ppo_mixture5_gaussian_native_h900_seed102/README.md) |
| PPO continuous Gaussian with state-dependent variance | None; from random initialization | Native seeds 600000-600299 and 700000-700299 | **23/300 (7.7%) and 22/300 (7.3%)** | Best at 100,352 of 250k staged decisions. An additional 150k all-native PPO continuation fell to 12/300 and 8/300. This is the best non-SAC-initialized PPO action-output result so far, but well below SAC's 295/300. [Run notes](ppo/experiments/ppo_state_dependent_std_native_h900_seed100/README.md), [paired results](ppo/experiments/ppo_action_outputs_native/paired_action_output_comparison.json) |
| SAC native-start fine-tune with HER4 | None; initialized from curriculum SAC | Same two native sets above | 295/300 (98.3%) on seed 600000; 294/300 (98.0%) on seed 700000 | 50k fine-tuning steps with 50% hindsight replay. No success improvement over the curriculum checkpoint. [Run and evaluations](sac/experiments/sac_state_stack4_native_her4_h900_seed92/) |

## Comparisons on identical starts

The PPO-SAC comparison matches the environment, reward, observations, action
repeat, episode horizon, and evaluation seeds, but training history matters.
The selected SAC policy was trained through earlier expert-free narrow, wide,
and native-start stages. Pure PPO trained from random weights for 500k
decisions and scored 0/300 on both native seed sets. A follow-up copied the
selected SAC actor into PPO: its step-0 actions and success outcomes matched
SAC exactly, and 150k PPO updates retained 295/300 and 292/300. This shows
PPO can fine-tune the strong actor without much loss; it does not show PPO
learns the task from scratch. See the [run notes](ppo/experiments/ppo_sac_actor_warmstart_native_h900_seed97/README.md).

| Comparison | Same starts | Result |
|---|---|---|
| Original PPO-LSTM vs DAgger round 4 | Narrow seeds 80000-80299 | PPO 1/300; DAgger 178/300 (59.3%). |
| DAgger vs its PPO fine-tune | Narrow seeds 70000, 80000, and 100000; 700 episodes | DAgger 401/700; PPO fine-tune 397/700. |
| DAgger vs expert-free SAC | Narrow seeds 120000-120299 | DAgger 169/300 (56.3%); SAC 300/300. The SAC run's paired comparison is recorded in [its evaluation artifact](sac/experiments/sac_state_stack4_seed76_v2/dagger_comparison_seed120000_300.json). |
| Wide SAC with vs without demonstrations | Wide seeds 70000-70099, both 100k | With demos 92/100; no-demo 67/100. Paired counts: both 62, demo-only 30, no-demo-only 5, neither 3. |
| SAC warm-start vs its initial checkpoint | Wide seeds 70000-70299 and narrow seeds 120000-120299 | Wide: 242→290/300 (paired both=238, warm-only=52, base-only=4, neither=6). Narrow retention: 300→299/300 (299 both, one base-only). The 25k wide checkpoint scored 269/300. |
| Exact warm-start vs scratch recipe | Wide seeds 125000-125024 and 250000-250024 | At 25k: warm 21/25, scratch 2/25. At 50k: warm 21/25, scratch 1/25. At 100k on the first set: warm 21/25, scratch 11/25 (both=7, warm-only=14, scratch-only=4, neither=0). At 150k on the second set: warm 25/25, scratch 18/25 (both=18, warm-only=7, scratch-only=0, neither=0). |
| Wide SAC warm-start vs scratch no-demo RLPD | Scheduled wide seeds 125000-125024, both at 25k fine-tuning | Warm-start 21/25 (84%); scratch 1/25 (4%). Same evaluation starts, different training recipes. |
| Native-start curriculum vs HER4 | Native seeds 600000-600299 | Both scored 295/300; paired both=291, curriculum-only=4, HER-only=4, neither=1. On a second fresh set (700000-700299), curriculum scored 295/300 and HER 294/300; paired both=289, curriculum-only=6, HER-only=5, neither=0. |
| Scratch PPO vs native-start SAC | Native seeds 600000-600299 and 700000-700299 | On each 300-start set, best PPO and final PPO each scored 0/300; SAC scored 295/300. Paired counts per set: both=0, SAC-only=295, PPO-only=0, neither=5. PPO Wilson 95% upper bound is 1.26%; SAC interval is 96.2-99.3%. [Detailed comparison](ppo/experiments/ppo_state_stack4_staged_native_h900_seed94/paired_native_comparison.json) |
| SAC actor initialization vs PPO fine-tuning | Native seeds 600000-600299 and 700000-700299 | Step-0 copied actor exactly matched SAC at 295/300 on both sets. After 150k PPO updates: 295/300 and 292/300. Paired outcomes after fine-tuning: first set both=290, PPO-only=5, SAC-only=5, neither=0; second set both=291, PPO-only=1, SAC-only=4, neither=4. [Detailed comparison](ppo/experiments/ppo_sac_actor_warmstart_native_h900_seed97/paired_native_comparison.json) |
| State-dependent variance PPO vs scratch continuous PPO | Same two native seed sets | New PPO 23/300 and 22/300; old continuous PPO 0/300 on both. Paired counts are 23 new-only and 22 new-only successes. [Detailed comparison](ppo/experiments/ppo_action_outputs_native/paired_action_output_comparison.json) |
| State-dependent variance PPO vs SAC | Same two native seed sets | New PPO 23/300 and 22/300; SAC 295/300 on each. Paired counts: first set both=21, new-only=2, SAC-only=274, neither=3; second set both=22, new-only=0, SAC-only=273, neither=5. [Detailed comparison](ppo/experiments/ppo_action_outputs_native/paired_action_output_comparison.json) |
| All-native continuation vs its PPO starting checkpoint | Same two native seed sets | Continuation 12/300 and 8/300, down from 23/300 and 22/300. Paired counts: first both=5, continuation-only=7, start-only=18; second both=4, continuation-only=4, start-only=18. [Detailed comparison](ppo/experiments/ppo_action_outputs_native/paired_action_output_comparison.json) |

## Earlier tests and current work

| Test | Result |
|---|---|
| Behavior cloning only | 35% on an older 100-start evaluation. |
| Geometry teacher | 63/100 on the older default reset range and 43/100 on one wide evaluation; teacher success was 50% in the narrow SAC data collection and 35.8% for the wide collection. |
| Original proximity/angle PPO reward | About 3% on the initial 100-start evaluation; potential-difference shaping removed its timeout incentive. |
| Joint action discretization | Five-bin paired actions performed better than the nine-bin test, which scored 19%. |
| DAgger reset-range ablation | On wide seeds 90000-90099, narrow-reset DAgger scored 48/100 while wide-reset DAgger scored 40/100; on narrow seeds 80000-80299 they scored 178/300 and 179/300. |
| SAC wide action-noise ablation | No-demo run with 0.1 Gaussian action noise stopped at 50k after 0/25 on its scheduled wide evaluation. |
| SAC expert-free warm-start transfer | Completed 150k wide fine-tuning. On fresh seeds, the 75k checkpoint scored 293/300 wide and 299/300 narrow; the 150k checkpoint scored 297/300 wide and 299/300 narrow. See [run directory](sac/experiments/sac_state_stack4_wide_warmstart_nodemo_seed88/). |
| Matched expert-free wide-start scratch control | Complete: 150k SAC with the same seed, architecture, replay, update ratio, and reset range as warm-start; random initialization and no demos. The selected checkpoint scored 256/300 wide and 267/300 narrow on the same fresh starts where warm-start scored 297/300 and 299/300. [Run directory](sac/experiments/sac_state_stack4_wide_scratch_nodemo_seed88/) |

The detailed historical PPO/DAgger summary is in [ppo/experiments/RESULTS.md](ppo/experiments/RESULTS.md), and the SAC experiment log is in [sac/RESULTS.md](sac/RESULTS.md). Expert-free SAC rollout GIFs are indexed in [the sample gallery](sac/visualizations/no_expert_samples/README.md).

