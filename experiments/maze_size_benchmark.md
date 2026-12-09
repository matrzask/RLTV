# Maze difficulty and training-time pilot

## Decision

Use the generated **11×11 maze with a 50,000-step pilot budget** as the next
candidate for the three-method noise comparison. Both DQN seeds first reached
100% greedy success at 35,000 steps and retained the optimal 20-step path at
every subsequent checkpoint through 50,000. The ready configuration is
[dqn_branching_11.json](../configs/dqn_branching_11.json).

Generated 9×9 is a cheaper alternative: it takes about the same time as the
original maze but learns more slowly. The 15×15 and 19×19 mazes are too difficult
at the tested 25,000-step budget to establish baseline readiness.

These are calibration results, not evidence about learnable versus random noise.
Before a final noise study, run ICM and RND pilots on the selected maze, then freeze
the layout, budget, reward settings and evaluation protocol across conditions.

## Implementation

[GridWorld](../src/rltv/env.py) supports the unchanged classic layout, seeded
branching mazes with odd dimensions of at least seven, and custom rectangular
text layouts. Generated layouts keep the TV on a two-step side branch near the
start. Maze seed is separate from training and episode seeds. Goal distance can
be specified when attainable. Custom layouts require closed boundaries, exactly
one S/G/T, and connectivity of all open cells.

Observations, rendering and all three agents support variable dimensions.
Run metadata records the actual layout, shortest paths, reachable cells and
observation size. Checkpoints retain their environment configuration.

## Matched 25,000-step comparison

Protocol: extrinsic-only DQN, condition A, training seeds 401 and 402, maze seed
17, the original DQN pilot hyperparameters, horizon 200, one PyTorch CPU thread.
Runs execute sequentially. Evaluation occurs at step zero and every 5,000 steps,
with 20 episodes per checkpoint and 50 at the end. The fixed deterministic task
makes repeated greedy episodes identical; the two training seeds are the
independent learning runs.

| Maze | Goal distance | Reachable cells | Final success, both seeds | Mean success AUC | Mean training time | Mean wall time |
|---|---:|---:|---:|---:|---:|---:|
| Classic 9×9 | 12 | 33 | 100% | 0.700 | 35.4 s | 37.0 s |
| Branching 9×9 | 16 | 31 | 100% | 0.400 | 35.4 s | 37.9 s |
| Branching 11×11 | 20 | 49 | 0% | 0.000 | 40.6 s | 45.4 s |
| Branching 15×15 | 28 | 97 | 0% | 0.000 | 44.2 s | 48.8 s |
| Branching 19×19 | 36 | 161 | 0% | 0.000 | 54.4 s | 59.1 s |

AUC is trapezoidal success-curve area divided by the common 25,000-step horizon.
Training time excludes frozen evaluation. Wall time includes evaluation and
checkpoint overhead during the training loop; process startup and initial model
construction are outside that timer. These are local runtime measurements,
not controlled hardware microbenchmarks.

At 25,000 steps, 11×11 had reached the goal during exploratory training 76 and
68 times, despite neither greedy policy succeeding. The 15×15 runs found it once
each; neither 19×19 run found it. Thus the larger failures include an exploration
bottleneck, while 11×11 also needs more time to consolidate a successful policy.

A separate uniform-random-action reference used 200 episodes per layout, seed
900000, and the same 200-step horizon. Success was 27%, 11%, 3%, 0% and 0% in
table order. This reference supports the difficulty ordering without claiming
that two trained seeds characterize all possible layouts.

## 11×11 budget follow-up

Two fresh runs repeated the same configuration and seeds with a 50,000-step
budget; these were not checkpoint resumes.

| Training seed | First and subsequently sustained successful checkpoint | Final success | Successful path | Training time | Wall time |
|---|---:|---:|---:|---:|---:|
| 401 | 35,000 | 50/50 | 20 steps | 80.9 s | 85.4 s |
| 402 | 35,000 | 50/50 | 20 steps | 79.7 s | 84.1 s |

Both curves have normalized AUC 0.350 over 50,000 steps. Do not compare this
directly with the 25,000-step AUC as though the horizons were equal. Sustained
success means every later measured checkpoint met the threshold; behavior
between checkpoints was not evaluated.

The full calibration used 350,000 training steps: ten 25,000-step runs and two
50,000-step follow-ups, plus evaluation and the random reference.

## Limits and next experiment

Only one generated layout per size was tested. Size, corridor geometry, goal
distance, observation width and network parameter count change together. Input
width grows from 388 to 1508, and Q-network parameters from 66,949 to 210,309.
The unchanged discount of 0.95 also reduces the value of more distant rewards.
This compares practical configurations; it does not isolate a causal size effect.

Keep the 11×11 layout fixed across methods and conditions, confirm ICM/RND
readiness at 50,000 steps, and compare learning curves, trigger counts and bonus
decay. A harder task need not produce a noisy-TV effect. Controlled predictability
probes remain necessary to interpret any behavioral difference. Use new training
seeds for the final study.

## Reproduction and outputs

```powershell
python -m rltv.benchmark_mazes --output results/maze_size_benchmark --sizes 9 11 15 19 --seeds 401 402 --maze-seed 17
python -m rltv.benchmark_mazes --output results/maze_size_benchmark --analyze-only
python -m rltv.train --config configs/dqn_branching_11.json --seed 401 --output results/maze_size_followup/branching_11_seed401_50k
python -m rltv.train --config configs/dqn_branching_11.json --seed 402 --output results/maze_size_followup/branching_11_seed402_50k
```

Raw configurations, layouts, checkpoints and metrics are under the ignored
[benchmark output](../results/maze_size_benchmark/) and
[follow-up output](../results/maze_size_followup/).
The benchmark exports `per_seed.csv`, `by_maze.csv`, `random_policy.csv`,
`comparison.png` and `layouts.png`. The follow-up plot is `learning.png`.
The principal measured results are preserved in this tracked report.

Validation: **81 tests pass**, including generated/custom layouts, all noise
conditions on a larger maze, and DQN/ICM/RND learning and checkpoint round trips
with variable observation dimensions.
