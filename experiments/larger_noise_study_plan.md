# Proposed larger three-method noise study

For the implemented execution path, see [OVERNIGHT.md](../OVERNIGHT.md).
The overnight runner retains the 66-run final matrix below and adds 20 readiness
pilots plus two controlled probes, for 86 training runs and 8.6 million training
steps. It replaces the manual execution/aggregation work described at the end
of this proposal. Its smoke batch passes; the full batch has not started.

Status: planned, not launched. The [manifest preparer](prepare_noise_study.py)
creates the exact 66-run proposal and six validated configuration files without
executing training. Confirm feasibility using the gates below before treating
these as frozen final-study settings.

The subsequent [11x11 settings calibration](icm_settings_calibration.md) supports
a provisional shared epsilon decay of **60k rather than 20k**. The preparer now
defaults to 60k (override with `--epsilon-decay`). The original prepared manifest
uses the earlier 20k schedule and is historical; the revised proposal is under
`results/proposed_noise_study_calibrated`. Confirm RND and 15x15 readiness and
A/C/D pilot bonus behavior before freezing this revision for final runs.

## Questions and scope

Compare DQN, DQN + ICM and DQN + RND under learnable versus random triggered
noise. Use 11×11 as the primary task and 15×15 as the harder stress test, with
maze seed 17 and goal distances 20 and 28. Analyze each maze separately.
Two sizes do not establish robustness to maze geometry: all conditions within
a size share one fixed layout. Extra geometry seeds are a later extension.

The [size calibration](maze_size_benchmark.md) establishes DQN readiness for
11×11 at 50k steps. The [ICM size pilot](maze_curiosity_pilot.md) tests whether
the existing curiosity setting improves learning at the matched 25k budget.
Neither pilot establishes a learnable/random-noise contrast on these mazes.

## Gate before the final batch

1. Run condition A for all three methods, both sizes and pilot seeds 401/402,
   at 100k steps: 12 runs and 1.2 million steps. Preserve unsuccessful outcomes.
   Existing 25k/50k runs are context, not substitutes for this common-horizon
   comparison. Restart fresh: current checkpoints do not support exact resumption.
2. Require DQN to reach at least 80% final greedy success on both pilot seeds
   for a maze to be described as a baseline-ready task. If 15×15 fails, retain
   it as an explicitly unsolved stress test or revise its difficulty and repeat
   calibration before any final noise runs. Do not silently drop bad seeds.
3. Check all methods for finite losses and bonuses, scale/clipping behavior,
   exploration coverage, goal discoveries and runtime. Curiosity methods do
   not have to beat DQN or pass the task gate: a measured failure is a result.
4. Confirm controlled C/D/E predictability probes still work, RND targets remain
   fixed, and each curiosity module learns repeated examples. Inspect the
   existing beta 0.01 before changing it. If reward scale is unusable, permit at
   most one additional predeclared candidate (beta 0.001), using the same A/C/D
   pilot seeds; record every attempt. Select for scale/stability and feasibility,
   not for the largest learnable/random difference.
5. Freeze settings and revise the proposal manifest if any gate changes them.
   An unsuccessful curiosity policy alone is not a reason to tune until it wins.

## Final run matrix

| Scope | Mazes | Methods | Conditions | Training seeds | Runs | Training steps |
|---|---:|---:|---|---|---:|---:|
| Primary comparison | 2 | 3 | A, C, D | 501, 502, 503 | 54 | 5.4 million |
| Exploratory controls | 2 | 3 | B, E | 501 | 12 | 1.2 million |
| Total | | | | | **66** | **6.6 million** |

Use 100,000 training steps per run, horizon 200, the current shared DQN settings,
and the existing method-specific ICM/RND settings provisionally. All settings
and layouts match across conditions. Match seed identifiers across methods
without assuming the different trajectories remain paired.

Evaluate at step zero and every 10k steps: 20 frozen greedy episodes, enlarged
to 50 at the final checkpoint. This is 250 episodes per run, at most 50,000
evaluation steps in addition to training. Total final-study evaluation is at
most 3.3 million steps. Repeated deterministic episodes check a policy; they
do not increase the count of independent training runs.

Run the 11×11 primary matrix first (27 runs), then the 15×15 primary matrix
(27), then B/E controls (12). Preserve the complete three-seed primary matrix
before expanding controls. If resources become limiting, the 11×11 primary
matrix is a useful bounded result; label any incomplete coverage explicitly.

## Compute and records

Budget the final study provisionally at **4–8 hours of sequential local CPU
time**, plus the readiness pilots, probes and analysis. This is an allowance,
not a measured promise: extrapolate actual 100k timings from the readiness gate,
especially RND and noisy conditions, before fixing the compute commitment.
Current size-pilot DQN runs take about 41–44 seconds of training per 25k steps;
ICM costs more because it computes bonuses, trains its encoder/predictors and
logs transition diagnostics. Evaluation overhead varies with success.

Start with one worker and one PyTorch thread per run for comparable timings.
Only increase workers after checking memory and throughput; do not compare
concurrent timings directly with sequential measurements. Readiness plus final
study totals 7.8 million training steps before any additional calibration.

Keep raw episode/evaluation/intrinsic/auxiliary CSVs, complete configurations,
resolved layouts, versions, device, Git state, checkpoints and separate training/
evaluation times. Record failures and partial runs. Archive complete results
outside the ignored results directory when distributing the experiment.

## Analysis decided in advance

- Primary task outcomes: per-run normalized success AUC over the common 100k
  horizon and final success. Show every seed, mean and range; three seeds support
  descriptive results rather than strong significance claims.
- For each maze and method, report C minus D, then each curiosity contrast minus
  the DQN contrast. Also compare each method against DQN within each condition.
- Report first goal discovery, training goal counts and first/sustained 80%
  evaluation checkpoint. Steps to goal are conditional on success; missing goal
  discovery and missing thresholds remain missing rather than zero.
- Explain behavior using triggers per 100 steps, distractor proximity, coverage,
  raw/scaled bonuses and clipping, split by trigger/non-trigger transitions.
  Use the first/last 20% of training and cumulative trigger exposure. No-trigger
  windows have missing trigger-conditioned means.
- Check ICM inverse accuracy/feature variance and RND target invariance. A high
  bonus by itself is not a distraction result: connect repeated triggering with
  poorer task progress. Select rollouts by median AUC, not by visual appeal.
- Treat B/E as exploratory. E helps separate transition unpredictability from
  observation diversity; controlled probes distinguish insufficient exposure
  from predictability or representation effects.

## Prepared execution specification

```powershell
python experiments/prepare_noise_study.py --output results/proposed_noise_study
```

The output contains six full configurations and `manifest.json`: exact run names,
seed identifiers, training budgets, resolved layouts, working directory and
argument arrays for all 66 invocations. Preparing it does not start the study.
After readiness checks, retain a frozen copy and execute its command arrays
with an appropriate scheduler that records failures and refuses overwrites.

The existing all-condition batch/comparison tools assume equal seed coverage
for A–E. Before the final study, adapt their aggregation to this deliberately
unbalanced matrix or add a manifest-driven aggregator; do not count absent
B/E seeds as failed runs. Verify manifest completeness, common settings and
layout equality before calculating contrasts.
