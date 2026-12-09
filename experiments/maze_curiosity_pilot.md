# ICM on harder mazes: matched DQN comparison

## Result

**The current ICM setting did not improve either size at 25,000 steps.**
Final greedy success and normalized success AUC were zero for both methods on
both seeds at both sizes: the ICM-minus-DQN difference is zero for both metrics.
Exploratory training reached the goal less often with ICM, at a higher runtime.

| Maze | Method | Final success, both seeds | Training goals, seeds 401 / 402 | Mean training time | Mean wall time |
|---|---|---:|---:|---:|---:|
| 11×11 | DQN | 0% | 76 / 68 | 40.6 s | 45.4 s |
| 11×11 | ICM | 0% | 1 / 1 | 88.4 s | 92.9 s |
| 15×15 | DQN | 0% | 1 / 1 | 44.2 s | 48.8 s |
| 15×15 | ICM | 0% | 0 / 0 | 112.5 s | 117.6 s |

ICM training costs about 2.18× DQN on 11×11 and 2.55× on 15×15 in these local
runs. Training excludes evaluation; wall time includes it. All four saved ICM
curves remain at zero success throughout, with no greedy evaluation TV triggers.
These results do not demonstrate a noisy-TV trap: condition A has a neutral patch.

On 11×11, first training goal discovery occurred at steps 16,341 / 1,579 for
ICM versus 4,168 / 6,562 for DQN. One ICM seed discovered the goal earlier but
did not consolidate a useful greedy policy. Neither 15×15 ICM seed discovered
the goal. This distinguishes discovery from learning a successful policy.

ICM diagnostics were finite throughout. Mean scaled bonuses were 0.677 / 0.565
on 11×11 and 0.571 / 0.465 on 15×15; multiplying by beta 0.01 gives mean
per-step weighted bonuses around 0.0046–0.0068. Clipping occurred on 2.1–2.6%
of transitions. Nonzero bonuses in a deterministic task can arise from the
learned representation and changing predictor; these summaries alone do not
identify the cause of the failed policies. Collection-time bonuses retained in
replay remain a possible learning complication, not an established explanation.

![Matched learning and training-time comparison](../results/icm_maze_pilot/comparison.png)

Only two training seeds and one layout per size were tested, with one unchanged
ICM setting. Zero success at this short budget does not establish that ICM can
never help. The earlier DQN 11×11 follow-up succeeded at 35k steps on both seeds;
this pilot does not include comparable longer ICM runs. The next useful check is
a common 100k-step feasibility pilot for all three methods, before the final
noise comparison, as specified in the larger-study plan.

## Follow-up diagnosis and settings experiment

The [diagnostic script](diagnose_maze_curiosity.py) summarizes first/last 5k-step
windows and one frozen rollout per saved policy, without updating any learner.
It exports `diagnostics.json` alongside the raw pilot results.

- 11×11 seed 401 moves once then repeats a wall collision for 199 steps.
  Seed 402 moves six times then repeats a wall collision for 194 steps.
- Both 15×15 policies alternate between the start and the next corridor cell
  for the whole 200-step episode. Neither repeatedly triggers the TV.
- Mean completed-episode coverage on 15×15 falls from 12.16/10.88 cells in the
  early window to 3.88/4.08 in the late window. Exploration narrows as epsilon
  decays to 0.05 by step 20k.
- Mean feature variance rises from 0.021–0.084 early to 1.99–2.92 late across
  the four runs. Inverse accuracy improves from 0.29–0.35 to 0.73–0.77, while
  raw bonuses do not consistently decline. This is compatible with a moving
  feature target; it is not evidence that the representation collapsed.

These observations describe how learning failed, not a proven causal mechanism.
Positive intrinsic rewards for repeated transitions, feature drift, and stale
replay rewards are plausible contributors. Inverse action prediction is also
ambiguous when different blocked actions produce the same observation. No
single ablation has yet separated these possibilities.

Recommended sequence, rather than a simultaneous parameter grid:

1. Establish a common 100k budget on 11×11 with DQN and ICM beta 0.01, seeds
   401/402, retaining the existing exploration schedule. The 25k result is
   censored by a budget at which even DQN is not ready.
2. Test the one additional predeclared ICM candidate, beta 0.001, on the same
   seeds and budget. This isolates bonus strength. Inspect coverage, first goal,
   success AUC, repeat-transition rewards, clipping and feature variance, not
   only final success. If choosing a beta for the noise study, use the same
   A/C/D pilot conditions and record every attempt as required by the study plan.
3. If exploration still contracts early, test epsilon decay over 60k instead of
   20k, with the same change applied to DQN and ICM. Then extend the chosen
   calibration to 15×15 and RND.
4. If the long-distance baseline remains weak, separately compare gamma 0.99
   with 0.95 across all methods. Greater gamma values may improve propagation
   of distant sparse rewards, but also increase the value of recurring bonuses.
   Do not combine this with the exploration change in the first ablation.

Leave encoder/loss changes and replay-bonus recomputation for a later explicit
algorithm ablation. Freeze settings before final seeds and do not select beta
to maximize C-minus-D. No new training sweep was launched for this diagnosis.

## Protocol details

Test the existing ICM configuration, without tuning, on branching 11×11 and
15×15 mazes, using maze seed 17 and training seeds 401/402. Compare against
the completed [DQN size benchmark](maze_size_benchmark.md), with exactly the
same layout, shared agent settings, condition A, 25,000 training steps and
200-step episode horizon. Goal distances are 20 and 28 steps respectively.

Evaluation is frozen and greedy at step zero and every 5,000 steps, with 20
episodes per checkpoint and 50 at the end. Training runs are the independent
units; deterministic episodes do not provide independent learned policies.

ICM uses the existing [pilot configuration](../configs/icm_pilot.json): beta
0.01, separate feature/inverse/forward networks, cumulative uncentered RMS
bonus scaling and clipping at five. All runs execute sequentially with one
PyTorch CPU thread. DQN measurements were collected in the previous session;
runtime ratios describe local runs rather than a controlled hardware benchmark.

This is a no-noise exploration/learning check. It cannot answer whether learnable
versus random visual noise causes distraction. No improvement is a valid result.

## Reproduction

From the repository root, with the project environment active:

```powershell
foreach ($mazeSize in @(11, 15)) {
    foreach ($pilotSeed in @(401, 402)) {
        python -m rltv.train --config configs/icm_pilot.json --maze branching --size $mazeSize --maze-seed 17 --condition A --seed $pilotSeed --steps 25000 --output "results/icm_maze_pilot/branching_${mazeSize}_seed${pilotSeed}"
        if ($LASTEXITCODE -ne 0) { throw 'ICM pilot failed' }
    }
}
python experiments/analyze_maze_curiosity.py
```

The [analysis script](analyze_maze_curiosity.py) verifies matching shared
configurations, resolved layouts, complete status and common training budgets.
It also checks that all logged ICM rewards and auxiliary metrics are finite,
then exports per-seed metrics, aggregate differences and learning/runtime plots.
Raw runs and checkpoints are under
[the pilot output](../results/icm_maze_pilot/), which is ignored by Git.

This pilot adds 100,000 training steps plus frozen evaluation, without rerunning
the existing 100,000-step DQN comparison subset. Failed learning outcomes are
retained. Future runs should use new output directories; training refuses to
overwrite existing results.

See the [larger study proposal](larger_noise_study_plan.md) for the next gates,
all-three-method run matrix, compute allowance and planned contrasts.
