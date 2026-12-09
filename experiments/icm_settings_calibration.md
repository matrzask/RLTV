# ICM settings calibration on the 11x11 maze

## Decision

Use the **60k epsilon decay and beta 0.01 provisionally** for the next ICM
readiness checks. Both ICM policies now solve the task reliably, but DQN still
learns faster. The weaker beta 0.001 did not help. No claim of an ICM advantage
is supported by these two-seed results.

Ten fresh runs completed: six in the beta stage and four in the exploration
follow-up, **one million training steps** plus frozen evaluation. No run failed
to execute; unsuccessful learned policies remain in the analysis. Training core
and algorithm definitions were unchanged throughout this calibration.

Ready pilot configurations: [DQN](../configs/dqn_branching_11_exploration.json)
and [ICM](../configs/icm_branching_11_exploration.json). The larger-study preparer
now proposes the same 60k schedule for all methods; the revised proposal is under
`results/proposed_noise_study_calibrated`. It remains provisional until RND,
15x15 and A/C/D pilot readiness checks. The final batch has not started.

## First-stage results: budget and beta

| Setting | Final success, seeds 401 / 402 | Mean success AUC | First sustained successful checkpoint | Training goal counts, seeds 401 / 402 | Mean training time |
|---|---|---:|---|---|---:|
| DQN | 100% / 100% | 0.6750 | 35k / 35k | 3346 / 3256 | 176.9 s |
| ICM beta 0.01 | 0% / 100% | 0.2625 | missing / 50k | 2 / 2569 | 386.6 s |
| ICM beta 0.001 | 0% / 0% | 0.0000 | missing / missing | 0 / 3 | 362.1 s |

The longer budget helps one original-strength ICM seed, but neither tested beta
beats DQN on final success or learning AUC. The weaker bonus does not improve
robustness. Its seed 402 first discovers the goal at step 82,948, without learning
a successful greedy policy by 100k. Original-strength seed 402 discovers it at
1,579 but only passes greedy evaluation at 50k. Thus early discovery alone is
not enough to explain task learning.

All logged ICM rewards and auxiliary metrics are finite. The mean scaled bonus
over 100k steps is 0.402 / 0.272 for beta 0.01 and 0.359 / 0.401 for beta 0.001.
Clipping fractions are 1.57% / 0.80% and 0.78% / 1.31%, respectively. These
checks rule out nonfinite arithmetic in the logs, not other implementation or
modeling limitations.

![Original schedule beta comparison](../results/icm_settings_11/comparison.png)

The exploration follow-up retains beta 0.01 because it produced one working
policy and higher mean AUC on condition A. This is an adaptive, exploratory
calibration choice; it is not evidence that 0.01 is universally optimal.

## Exploration follow-up results

Only epsilon decay changed, equally for DQN and ICM: 60k instead of 20k steps.
The maze, horizon, budget, discount, optimizers and beta 0.01 remained fixed.

| Setting | Final success, seeds 401 / 402 | Mean success AUC | First sustained successful checkpoint | Training goal counts, seeds 401 / 402 | Mean training time |
|---|---|---:|---|---|---:|
| DQN, 60k decay | 100% / 100% | 0.825 | 15k / 25k | 3159 / 3111 | 151.5 s |
| ICM beta 0.01, 60k decay | 100% / 100% | 0.650 | 35k / 40k | 3003 / 2891 | 340.6 s |

Both ICM policies retain their successful optimal 20-step paths at every
subsequent measured checkpoint through 100k. Final greedy coverage is 21 cells
for all four policies. ICM mean AUC improves by 0.3875 from its original schedule;
DQN improves by 0.150. Under the matched 60k schedule, ICM-minus-DQN AUC is
-0.200 / -0.150 for seeds 401 / 402, mean -0.175. Final success differences are
zero. The schedule improves reliability without establishing an ICM advantage.

At 30k steps, the ICM follow-ups have 84 / 64 training goal discoveries versus
1 / 1 for the original schedule. This supports an exploration-scheduling
bottleneck in these runs, rather than a purely insufficient final budget.
Training goal counts at 100k need not increase under a better schedule: sustained
random exploration also spends more steps away from an already successful path.

Logged ICM metrics remain finite, mean scaled bonus is 0.379 / 0.308 and clipping
fractions are 0.83% / 0.91%. Local timing differences between stages are not
controlled hardware effects; compare learning in environment steps first.

![Longer exploration schedule](../results/icm_settings_11_exploration/comparison.png)

These are exploratory calibrations with reused pilot seeds and one geometry.
They identify a usable candidate, not an independently confirmed optimum.
Next validate RND on 11x11, all methods on 15x15, and bonus behavior in A/C/D;
then freeze the shared schedule and method settings before using final seeds.

## Protocol and purpose

Separate insufficient training time from the strength of the intrinsic reward.
Run DQN, ICM beta 0.01 and ICM beta 0.001 from scratch for 100,000 training steps
each, using pilot seeds 401 and 402. This is six runs and 600,000 training steps,
plus evaluation. Do not treat existing 25k/50k runs as resumed trajectories.

All six share the branching 11x11 layout (maze seed 17, goal distance 20),
condition A, horizon 200, discount 0.95 and epsilon decay from 1.0 to 0.05 over
20,000 steps. Keep all other network and optimizer settings unchanged from the
original pilot. Evaluate frozen greedy policies every 5k steps, with 20 episodes
per checkpoint and 50 at the end. Use the same training horizon for AUC contrasts.

Two worker processes each use one PyTorch CPU thread. Wall/training times are
local measurements with concurrency; do not compare them directly with older
sequential timings. Seed identifiers remain matched without assuming that
trajectories remain paired after different rewards change the learned policy.

The [runner and analyzer](run_icm_settings.py) writes configurations and a
resolved-layout manifest before starting. It preserves failed runs and logs,
rejects overwrites, validates completed configurations and layouts, and checks
ICM reward and auxiliary diagnostics for finite values.

## Interpretation decided before results

- Higher final success and AUC with more goal discovery/coverage support useful
  exploration. Final success alone can hide a substantial learning delay.
- Improvement from a longer budget does not establish that ICM is better than
  DQN. Compare both at 100k, including failures and intermediate regressions.
- Improvement with beta 0.001 suggests that the original bonus was too influential
  for this setting; it does not identify a universally optimal beta.
- If both bonuses remain weak while coverage narrows, a separate epsilon-decay
  experiment (60k versus 20k) can test exploration scheduling. Apply the same
  change to DQN. Avoid combining it with a discount change in the first ablation.
- These are two-seed no-noise calibration results, not final-study evidence or
  a learnable/random-noise contrast. Check A/C/D on pilot seeds before freezing
  one beta across final conditions. Never select for the largest C-minus-D gap.

## Why ICM has no automatic advantage

ICM rewards error in predicting learned features, rather than distance to the
goal or new-cell visitation. The original paper demonstrates useful exploration
on selected tasks; it is not a guarantee of higher extrinsic return for every
environment and policy learner. Its original experiments use A3C, while this
project uses DQN replay and collection-time bonuses, with separately trained
features. See [Pathak et al., ICML 2017](https://proceedings.mlr.press/v70/pathak17a.html).

Our [earlier diagnosis](maze_curiosity_pilot.md) found wall collisions and
two-cell loops, feature drift, and a shrinking exploration footprint. Potential
contributors include positive rewards for familiar transitions, moving feature
targets, and old bonuses retained in replay. The beta comparison tests reward
strength, not each of these mechanisms separately. Representation/loss and
replay-bonus changes would be explicit algorithm ablations, beyond this sweep.

There is a direct objective mismatch: DQN maximizes discounted extrinsic reward,
whereas ICM-DQN maximizes discounted extrinsic plus intrinsic reward. For an
illustrative stationary counterexample, a loop earning 0.05 intrinsic reward
per step has discounted value 1 at gamma 0.95; an otherwise bonus-free path to
a unit reward on step 20 has value about 0.377. The current beta 0.01 and clip
5 permit a per-step bonus of 0.05. This is not a claim that the measured loops
actually earn the cap indefinitely, but it shows why adding curiosity cannot
guarantee improved extrinsic return. Beta 0.001 lowers that bonus cap to 0.005.

## Reproduction

If the beta comparison still shows poor coverage, the follow-up retains the
100k horizon and changes epsilon decay to 60k for both DQN and one ICM candidate.
Choose that candidate from condition-A feasibility, report this adaptive choice,
and treat it as exploratory calibration. It is not a new final-study result.
For example, to retain the original beta:

```powershell
python experiments/run_icm_settings.py --output results/icm_settings_11_exploration --workers 2 --epsilon-decay 60000 --settings dqn icm_001
```

```powershell
python experiments/run_icm_settings.py --output results/icm_settings_11 --workers 2
python experiments/run_icm_settings.py --output results/icm_settings_11 --analyze-only
```

Use a fresh output directory for another batch. Outputs include `manifest.json`,
complete per-run configurations, raw training/evaluation/ICM metrics,
evaluation-only checkpoints, per-run logs, `batch_status.json`, `per_seed.csv`,
`by_setting.csv`, matched-seed `contrasts.csv` and `comparison.png`.
