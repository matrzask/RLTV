# DQN comparison across all noise conditions

## Result

All five conditions reach 100% final greedy success on both pilot training seeds,
with the optimal 12-step goal path. The learnable-versus-random comparison shows
almost identical mean learning efficiency and opposite effects across seeds.
These runs show no persistent distractor trap for the extrinsic-only baseline.

![DQN learning curves and distractor behavior](../results/noise_comparison/comparison.png)

## Protocol

Ten fresh runs used seeds 101 and 102 in every condition, 25,000 training steps
each, and the unchanged [pilot settings](../configs/dqn_pilot.json): sparse +1 goal
reward, full observations, standard DQN, learning rate 0.0003, discount 0.95,
and the same exploration schedule. No condition-specific tuning was performed.
The batch reran A rather than combining historical attempts with new noise runs.
Total training budget was 250,000 environment steps, plus frozen evaluation.

Evaluation used each agent's own condition, greedy actions, 20 episodes at step
zero and every 5,000 steps before the final checkpoint, and 50 final episodes.
Evaluation randomness was separate from training and matched by seed identifier
across conditions. Each final success value below is 50/50 for each of two
independent training runs. Repeated episodes in deterministic A are identical;
episodes are not independent training replicates.

## Task performance

Normalized success-curve area (AUC) integrates greedy success against training
steps and divides by 25,000. Larger values mean better success throughout the
measured training horizon. Condition means give both training seeds equal weight.

| Condition | Final success, each seed | Final goal steps, each seed | AUC seed 101 | AUC seed 102 | Mean AUC |
|---|---|---|---|---|---|
| A: no noise | 100% | 12 | 0.700 | 0.500 | 0.600 |
| B: persistent random | 100% | 12 | 0.750 | 0.810 | 0.780 |
| C: triggered learnable | 100% | 12 | 0.630 | 0.490 | 0.560 |
| D: triggered random | 100% | 12 | 0.500 | 0.610 | 0.555 |
| E: random pattern library | 100% | 12 | 0.680 | 0.560 | 0.620 |

For the primary C-minus-D contrast, final success differs by zero on both seeds.
The AUC contrast is +0.130 for seed 101 and -0.120 for seed 102, averaging +0.005.
There is no consistent direction across these two pilots. B has the highest
observed mean AUC, but two seeds do not establish that persistent noise improves
learning. Intermediate checkpoints fluctuate, including failures after earlier
successes; the learning curves preserve these outcomes.

## Distractor behavior

All ten final greedy policies have zero valid triggers and zero time within
Manhattan distance one of the distractor. Completed training episodes ending in
the last 20% of training also have zero valid triggers in every run. Training
proximity remains slightly positive because epsilon-greedy exploration continues.

| Condition | Total valid training triggers, seed 101 | Total valid training triggers, seed 102 |
|---|---|---|
| A | 139 | 162 |
| B | 240 | 202 |
| C | 231 | 151 |
| D | 202 | 222 |
| E | 193 | 201 |

Totals cover completed training episodes. Interactions occur during early
exploration, so the triggered conditions were exercised, but interaction counts
were not forced to match. A counts valid neutral interactions under the same
rule. These observations support goal-directed final baseline policies rather
than persistent distractor seeking. They do not measure whether a curiosity
model learns or suppresses the noise.

## Interpretation and limits

The baseline can solve the current maze despite all implemented noise sources.
That makes it a useful control for the upcoming curiosity experiments: a later
ICM/RND failure must be compared with this extrinsic-only behavior. The present
study does not yet test the project's curiosity-specific hypotheses.

This is a two-seed pilot on one maze and one fixed pattern library, with a
25,000-step budget. No significance or equivalence claim is warranted. Triggered
noise occurs only on valid interaction, and final policies avoid that interaction;
persistent B remains visually random while they navigate. C versus E holds the
pattern library fixed, while D additionally changes observation diversity.

## Evidence and reproduction

The generated [manifest](../results/noise_comparison/manifest.json) and
[configuration snapshot](../results/noise_comparison/batch_config.json) define the
batch. Each run has its own configuration, versions, log, metrics, and final
policy. The local execution used Python 3.12.9, PyTorch 2.15.0+cpu, NumPy 2.5.5,
and Gymnasium 1.4.0, with two worker processes and one PyTorch thread per worker.

- [Individual training-seed metrics](../results/noise_comparison/per_seed.csv).
- [Condition means and seed ranges](../results/noise_comparison/by_condition.csv).
- [Learnable-minus-random contrasts](../results/noise_comparison/primary_contrast.csv).
- [Comparison figure](../results/noise_comparison/comparison.png).

With the project environment activated, use a fresh directory to rerun:

```powershell
python -m rltv.compare --output results/noise_comparison_repeat --workers 2
```

To regenerate tables and figures from this completed batch:

```powershell
python -m rltv.compare --output results/noise_comparison --analyze-only
```

Raw outputs are ignored by Git; this record preserves the principal results in
the repository. The correctness suite passes 27 tests, including checks that
comparison rejects missing or mismatched runs and preserves individual seed
contrasts and the declared late-training window.
