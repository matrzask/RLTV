# DQN baseline pilot record

## Readiness result

The no-noise baseline passes the milestone's initial readiness gate on pilot
training seeds 101 and 102. Both final policies achieve 50/50 greedy successes
in 12 steps, the shortest path, after 25,000 training steps. Independent evaluation
of each saved checkpoint using the evaluation CLI's seed suite also achieves
50/50 successes in 12 steps. In this fixed deterministic condition, repeated
episodes are identical; the two training seeds are the independent pilot runs.

These are implementation and feasibility results. They are not final research
runs, and do not establish robustness to noise or superiority of any method.

## Attempts

All attempts used the same fixed maze, sparse +1 goal reward, full 388-element
observation, 128/128 MLP, batch size 64, replay capacity 30,000, update frequency
four steps, and epsilon 1.0 to 0.05 over 20,000 steps. No shortest-path supervision,
reward shaping, action masking, curiosity, or demonstrations were used in training.

| Attempt | Seeds | Learning rate | Discount | Target copy interval | Final greedy success |
|---|---|---|---|---|---|
| Initial | 101, 102 | 0.001 | 0.99 | 500 steps | 0/50 for both |
| Revised | 101, 102 | 0.0003 | 0.95 | 250 steps | 50/50 for both |

The initial runs reached the goal during exploration (38 and 72 successful
training episodes respectively), but their final greedy policies failed. A trace
of seed 101 showed repeated downward wall collisions at position (1, 5). This
motivated a bounded baseline-stability revision before any noise comparisons.
The three changed settings were revised together; these runs do not isolate
which individual setting caused the improvement. The maze and reward did not change.

The revised settings are in [the pilot configuration](../configs/dqn_pilot.json).
The original resolved settings remain in each initial run's generated metadata.
Local run directories are ignored by Git; the results below preserve the concise
record in the repository.

| Training step | Revised seed 101 success | Revised seed 102 success |
|---|---|---|
| 0 | 0% | 0% |
| 5,000 | 100% | 100% |
| 10,000 | 0% | 0% |
| 15,000 | 100% | 0% |
| 20,000 | 100% | 100% |
| 25,000 | 100% | 100% |

Intermediate policies were unstable, so the final readiness result should not be
read as uniform success throughout training. Normalized success-curve areas were
0.70 and 0.50. Final goal lengths were 12 in both runs. Evaluation used 20 episodes
per checkpoint and 50 at the final checkpoint.

| Revised run | Training steps | Evaluation steps | Training successes | Wall time |
|---|---|---|---|---|
| Seed 101 | 25,000 | 9,320 | 1,114 | 34.7 seconds |
| Seed 102 | 25,000 | 13,080 | 904 | 35.6 seconds |

Wall times include periodic evaluation. The runs executed concurrently on CPU
with one PyTorch thread per process; these numbers are local feasibility measures.
The validated environment used Python 3.12.10, NumPy 2.5.5, Gymnasium 1.4.0,
PyTorch 2.15.0, Matplotlib 3.11.2, and pytest 9.2.0. Code was uncommitted at the
time of these pilots; generated metadata records the base commit and dirty status.

## Local evidence and reproduction

- Initial attempts: [seed 101](../results/dqn_A_seed101/config.json) and
  [seed 102](../results/dqn_A_seed102/config.json).
- Revised attempts: [seed 101 summary](../results/dqn_A_seed101_v2/summary.json) and
  [seed 102 summary](../results/dqn_A_seed102_v2/summary.json).
- [Learning curves](../results/baseline.png).

Run the following from the repository root, using fresh output directories:

```powershell
.venv312/Scripts/python.exe -m rltv.train --config configs/dqn_pilot.json --seed 101 --output results/reproduce_A_101
.venv312/Scripts/python.exe -m rltv.train --config configs/dqn_pilot.json --seed 102 --output results/reproduce_A_102
.venv312/Scripts/python.exe -m rltv.evaluate results/reproduce_A_101/policy.pt --episodes 50 --trace
.venv312/Scripts/python.exe -m rltv.plot results/reproduce_A_101 results/reproduce_A_102 --output results/reproduce_baseline.png
```

The correctness suite passes 24 tests, covering the environment API, noise
invariants, rewards and endings, bootstrapping, target updates, replay storage,
evaluation isolation, exact short-run reproducibility, and checkpoint round trips
in both A and D. The 25,000-step training results above are the separate learning
check; the short tests do not claim to verify convergence.

## Next experiment boundary

Keep seeds 101 and 102 designated as pilot seeds. Before final experiments,
validate ICM/RND and reward scaling, then freeze a common configuration and a
separate final seed list. Avoid choosing settings to enlarge a C-versus-D gap.
