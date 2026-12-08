# RLTV

Experiments on learnable versus random distractions in reinforcement learning.
The first implementation provides a Gymnasium GridWorld and an extrinsic-only
DQN baseline. The [milestone](MILESTONE.md) describes the planned curiosity study;
ICM and RND are subsequent work.

## Setup

Use Python 3.12 for the validated setup. From the repository root, with `uv`:

```powershell
uv venv .venv312 --python 3.12
uv pip install --python .venv312/Scripts/python.exe -e ".[dev]"
.venv312/Scripts/python.exe -m pytest -q
```

Alternatively, create a Python virtual environment with your preferred tooling
and install the project with `pip install -e ".[dev]"`. The commands below use the
Windows environment path; on Linux/macOS substitute its `bin/python` executable.

## Inspect the environment

```powershell
.venv312/Scripts/python.exe -m rltv.demo --condition A
.venv312/Scripts/python.exe -m rltv.demo --condition C --interactions 9
.venv312/Scripts/python.exe -m rltv.demo --condition D --interactions 9
.venv312/Scripts/python.exe -m rltv.demo --condition E --interactions 9
.venv312/Scripts/python.exe -m rltv.demo --condition B --interactions 9
```

The fixed 9 by 9 maze has a 12-step shortest goal path and a distractor in a side
branch two steps from the start. Movement and interaction each consume one step.
Only reaching the goal gives reward (+1); episodes truncate after 200 steps.
Wall collisions and invalid interactions consume a step without moving the agent.

| Condition | Patch behavior |
|---|---|
| A | Constant zero patch |
| B | Independent balanced random pattern every step |
| C | Valid interaction advances an eight-pattern deterministic cycle |
| D | Valid interaction samples a new independent balanced random pattern |
| E | Valid interaction samples with replacement from C's eight-pattern library |

The observation is a 388-element float32 vector: four flattened 9 by 9 planes
(walls, agent, goal, distractor), followed by an 8 by 8 binary patch. Every active
pattern has exactly 32 active pixels. C/D/E use the same initial library-pattern
distribution; their patch stays unchanged between valid interactions. The library
is fixed by `pattern_seed`, independently of episode randomness. Repeats in D/E
are allowed. C's currently visible pattern identifies the cycle phase.

The [environment implementation](src/rltv/env.py) supports `ansi` rendering and
`rgb_array` rendering without a GUI dependency. `shortest_path()` supplies a
breadth-first path for validation and scripted rollouts; training never uses it.

## Train the baseline

```powershell
.venv312/Scripts/python.exe -m rltv.train --config configs/dqn_pilot.json --seed 101 --output results/dqn_A_seed101
.venv312/Scripts/python.exe -m rltv.train --config configs/dqn_pilot.json --seed 102 --output results/dqn_A_seed102
```

Output directories must be new: rerunning a command cannot overwrite an existing
experiment. Use a different directory name for each attempt. A short integration
run can use `--steps 1000`; this does not establish that the policy has learned.
Use `--condition C` or `--condition D` to train the same baseline with noise.

The [pilot configuration](configs/dqn_pilot.json) uses 25,000 training steps,
two 128-unit ReLU hidden layers, Adam, uniform replay, Huber loss, gradient
clipping, and a hard target-network copy every 250 environment steps. It uses
standard DQN maximum-target values, not Double DQN. The learning rate is 0.0003
and discount is 0.95. Epsilon decreases linearly from 1.0 to 0.05 over 20,000
steps. Learning starts at step 1,000, with a batch of 64 every four steps.

The baseline receives extrinsic reward only, and sees the full noise patch.
True goal termination stops bootstrapping. Time-limit truncation bootstraps from
the actual final observation, before reset. Separate generators control network
initialization, exploration, replay sampling, environment noise, and evaluation.
The validated execution uses CPU and one PyTorch thread.

Evaluation is greedy and frozen, at step zero and every 5,000 steps. Intermediate
checkpoints use 20 evaluation episodes; the final checkpoint uses 50. Evaluation
uses the training condition and the same independent evaluation seed suite at
each checkpoint. In deterministic A, repeated greedy episodes follow the same
trajectory; variation across training seeds is the relevant independent evidence.

Each output directory contains:

- `config.json`: resolved settings, seed streams, software versions, platform,
  commit and dirty status, and metric definitions.
- `episodes.csv`: completed training episodes, rewards, lengths, successes,
  valid triggers, distractor proximity, coverage, and epsilon. An unfinished final
  episode contributes training steps but has no completed-episode row.
- `evaluations.csv`: success, successful-only steps to goal, distractor metrics,
  mean training loss since the preceding evaluation, and elapsed time.
- `policy.pt`: final online network and configuration for evaluation. This is
  an evaluation checkpoint; exact training resumption is not supported.
- `summary.json`: final evaluation, normalized success-curve area, training and
  evaluation step counts, and runtime. CLI failures record `failure.json` when
  an output directory has already been created.

Valid triggers are counted even in A, where interacting leaves the patch neutral.
Proximity means post-step Manhattan distance at most one from the distractor.
Evaluation metrics pool trigger/proximity counts over evaluation steps. Learning
curve area uses trapezoidal integration divided by the training-step horizon.

## Evaluate and plot

```powershell
.venv312/Scripts/python.exe -m rltv.evaluate results/dqn_A_seed101/policy.pt --episodes 50 --trace
.venv312/Scripts/python.exe -m rltv.plot results/dqn_A_seed101 results/dqn_A_seed102 --output results/baseline.png
```

`--trace` prints an additional greedy trajectory for inspecting loops, collisions,
and goal-reaching. The plot shows each run's evaluation success and trigger rate.
The evaluation CLI uses a separate default seed suite from training evaluations.

Generated outputs and virtual environments are ignored by Git. Keep the chosen
configuration and a concise experimental record in version control; the initial
baseline attempts are recorded in the [pilot ledger](experiments/baseline_pilots.md).

## Compare all noise conditions

With the project environment activated, run a matched ten-run batch (five
conditions, seeds 101 and 102, 25,000 training steps per run):

```powershell
python -m rltv.compare --output results/noise_comparison --workers 2
python -m rltv.compare --output results/noise_comparison --analyze-only
```

The first command requires a new output directory and freezes a copy of the
configuration for every run. The second regenerates the analysis from a completed
batch. Use `--config`, `--seeds`, and `--workers` to configure another batch.
Each run gets its own log, raw metrics, and final policy checkpoint. The batch
also produces `per_seed.csv`, `by_condition.csv`, `primary_contrast.csv`, and
`comparison.png`. Aggregates give every training seed equal weight; plotted
bands show the seed range, not confidence intervals. Training trigger metrics
cover completed episodes ending in the last 20% of training.

The [noise comparison record](experiments/noise_comparison.md) contains the
matched pilot results and their interpretation. These are extrinsic-only DQN
experiments; curiosity-related trapping requires the later ICM/RND comparison.
