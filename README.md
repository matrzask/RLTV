# RLTV

Experiments on learnable versus random distractions in reinforcement learning.
The implementation provides a Gymnasium GridWorld, an extrinsic-only DQN
baseline, and DQN with ICM or RND. The [milestone](MILESTONE.md) describes the
curiosity study and remaining experimental scope.

## Overnight study

Run the complete exploratory study, including readiness pilots, controlled
probes, all three methods, both maze sizes and all noise conditions:

```powershell
.\.venv\Scripts\python.exe -u -m rltv.overnight --output results/overnight --workers 2
```

See [OVERNIGHT.md](OVERNIGHT.md) for the exact matrix, time allowance, restart
commands and output guide. The default has 86 training runs (8.6 million steps)
plus two controlled probes. It freezes configurations, skips validated completed
runs on restart, preserves failed attempts and generates analysis automatically.
The [PowerShell launcher](scripts/run_overnight.ps1) provides the same defaults.
The first full batch completed 88/88 jobs. See its
[report](results/overnight/analysis/REPORT.md): 11×11 provides informative
comparisons, while every 15×15 final policy failed at the tested budget.

### Higher-seed 11×11 follow-up

The follow-up freezes the same settings and expands A/C/D to **10 seeds per
method**: existing seeds 501–503 plus new seeds 504–510. This adds 63 runs and
6.3 million training steps. B/E remain single-seed exploratory controls.

```powershell
# Prepare a new extension, validating and referencing the original data:
.\.venv\Scripts\python.exe -m rltv.extend_study --source results/overnight --output results/seed_extension_11 --total-seeds 10
# Execute the prepared extension, or restart it after an interruption:
.\.venv\Scripts\python.exe -u -m rltv.overnight --output results/seed_extension_11 --resume --retry-failed --workers 2
```

Preparation refuses an existing output directory. Once prepared, use only the
second command. Original runs are read-only references; retain the source
results directory. The combined report is written under
`results/seed_extension_11/analysis/REPORT.md`, with `by_cohort.csv` separating
the original three seeds from the seven added after inspecting the first study.
Batch progress is recorded in `status.json` and per-attempt logs.

### Remaining milestone work

- Finish the fixed-settings seed extension, reporting both combined and new-seed
  results, per-seed C-minus-D effects and differences relative to DQN.
- Export representative frozen-policy rollouts using a predeclared selection
  rule (median AUC), plus a separately labeled ICM distractor-seeking case.
- Relate late trigger bonuses to cumulative interactions and task progress;
  distinguish a high bonus from a demonstrated behavioral distraction.
- Write the final comparative report with probe results, controls, failures,
  variability and reproduction instructions. Preserve the raw experiment data.

Keep 15×15 as an unsolved stress test for this milestone. Increasing its
complexity or tuning until curiosity wins is not required for completion.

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

The default 9 by 9 maze has a 12-step shortest goal path and a distractor in a side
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

The observation is a float32 vector with `4 * height * width + 64` elements:
four flattened grid planes (walls, agent, goal, distractor), followed by an
8 by 8 binary patch. The default maze has 388 inputs. Every active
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
matched pilot results and their interpretation. These extrinsic-only experiments
provide the baseline for the [ICM comparison](experiments/icm_comparison.md).

## Train and compare ICM

With the project environment activated:

```powershell
python -m rltv.probe_icm --output results/icm_probes_new
python -m rltv.train --config configs/icm_pilot.json --condition D --seed 101 --output results/icm_D_new
python -m rltv.compare --config configs/icm_pilot.json --output results/icm_noise_new --workers 2
python -m rltv.compare_methods --dqn results/noise_comparison --icm results/icm_noise_new --output results/dqn_vs_icm_new
```

Every new output directory must be unused. The ICM batch uses the same five
conditions, two training seeds, DQN settings, and 25,000-step training horizon as
the baseline. The cross-method comparison checks that shared settings and seed
lists match, and produces learning curves, trigger diagnostics, per-seed metrics,
and the difference between the methods' C-minus-D contrasts.

The [ICM implementation](src/rltv/icm.py) has its own encoder (the full observation, 128-unit
ReLU hidden layer, 32 features), inverse model (two feature vectors to a 128-unit
hidden layer and five action logits), and forward predictor (current features and
one-hot action to a 128-unit hidden layer and predicted next features). Its
initialization stream leaves DQN's initialization, exploration, and replay streams
unchanged. No encoder or optimizer is shared with the Q-network.

The inverse model learns to predict the action from consecutive observations.
Only its loss trains the feature encoder; forward-model inputs and targets are
detached. The auxiliary loss is `0.8 * inverse_cross_entropy + 0.2 * forward_loss`.
The forward loss, also used as raw intrinsic reward, is
`0.5 * mean((predicted_next_features - actual_next_features)^2)`, averaged over
the 32 features. This gradient routing and feature averaging are explicit choices
for this course-scale ICM implementation, rather than an exact reproduction of
the original paper's training setup.

Training reward is `extrinsic_reward + 0.01 * scaled_intrinsic_reward`. Scaling
divides by the cumulative uncentered RMS of raw bonuses, including the current
bonus, with a 0.0001 denominator floor and a scaled-reward cap of 5. There is no
mean subtraction. All conditions use these same [ICM settings](configs/icm_pilot.json).
Curiosity is computed before learning on a collected transition. Its raw and
scaled values, together with the extrinsic reward, are stored in replay; bonuses
are not recomputed later, so replay can contain stale curiosity rewards.

ICM receives the same replay minibatch as DQN and updates on the same schedule,
using a separate Adam optimizer. Evaluation uses the learned Q-policy with no
curiosity calculations, auxiliary updates, or normalization updates. Its task
metrics remain extrinsic-only. Policy checkpoints also preserve ICM weights and
scaling statistics for inspection; they still do not support exact resumption.

ICM runs add `intrinsic.csv` (every collection-time raw/scaled/weighted bonus,
scale, clipping indicator, trigger, and task reward) and `auxiliary.csv` (forward
and inverse losses, inverse accuracy, and feature variance). The method comparison
separates trigger and non-trigger bonuses in the first and last 20% of training.
No-trigger groups have missing reward means, rather than artificial zeros.

The scripted probe compares equal exposure to C/D/E with matched current pattern
inputs and independent held-out next draws. A direct pixel predictor verifies
the intended predictability difference. ICM probes also record feature variance;
the constant interaction action makes their inverse task trivial, so they cannot
alone establish that useful action features have been learned. Separate tests
check inverse learning on distinguishable actions.

See the [ICM experiment record](experiments/icm_comparison.md) for feasibility
checks, controlled-probe results, and matched comparisons with DQN.

## Train RND and compare all three methods

With the project environment activated:

```powershell
python -m rltv.probe_rnd --output results/rnd_probes_new
python -m rltv.train --config configs/rnd_pilot.json --condition D --seed 101 --output results/rnd_D_new
python -m rltv.compare --config configs/rnd_pilot.json --output results/rnd_noise_new --workers 2
python -m rltv.compare_methods --dqn results/noise_comparison --icm results/icm_noise_comparison --rnd results/rnd_noise_new --output results/three_methods_new
```

All new output directories must be unused. The [RND configuration](configs/rnd_pilot.json)
uses the same five conditions, training seeds, DQN settings, and 25,000-step
budget as the previous batches. Beta is fixed at 0.01 across conditions, with
the same cumulative RMS normalization, 0.0001 floor, and scaled-bonus cap of 5
used for ICM. Shared reward scaling lives in [the curiosity utilities](src/rltv/curiosity.py).

The [RND module](src/rltv/rnd.py) maps the full next observation through a frozen
random target (the full observation, one 128-unit ReLU hidden layer, 32 outputs) and an
independently initialized predictor (two 128-unit ReLU hidden layers, 32 outputs).
The raw bonus and predictor loss are the mean squared output error. Only the
predictor is included in its optimizer. Target gradients are disabled and its
mode remains evaluation even when the module enters training mode. Its weights
are never copied from the predictor or updated by DQN's target-network sync.

The predictor uses the same replay minibatch and update schedule as DQN, with a
separate Adam optimizer. The bonus is calculated before learning on a collected
transition and stored in replay, so stale bonuses remain a limitation. RND uses
an independent initialization stream and preserves DQN's initialization and
exploration/replay streams. Evaluation never calculates or updates curiosity.
Checkpoints preserve both RND networks and scaling statistics for evaluation and
inspection; exact training resumption is not supported.

RND writes the same collection-time `intrinsic.csv` as ICM. Its `auxiliary.csv`
contains predictor loss and target/predictor output variance. Three-method
comparison outputs include per-seed metrics, condition means, C-minus-D
contrasts for every method, differences from the DQN contrast, intrinsic reward
windows with group counts, auxiliary windows, and learning/bonus plots.

The RND probe uses ordered C and shuffled E batches containing exactly the same
observation multiset at each update, plus D batches containing fresh random
patterns. It verifies frozen target weights before and after training and reports
held-out errors across three seeds. Random environmental transitions do not make
the RND target mapping random for a fixed observation: familiarity and predictor
generalization matter, rather than transition predictability alone.

See the [RND and three-method experiment record](experiments/rnd_comparison.md)
for the matched pilot results and limitations.

## Configure maze layouts and sizes

The original layout remains the default `classic` maze, so old configurations
and checkpoints retain their original observations. Named maze settings belong
in the `environment` section of any training JSON configuration:

```json
{
  "maze": "branching",
  "height": 15,
  "width": 15,
  "maze_seed": 17,
  "goal_distance": 28,
  "condition": "C",
  "max_steps": 200
}
```

Branching mazes use deterministic randomized depth-first generation, odd
dimensions of at least seven, a fixed start, and a reserved two-step TV side
branch. A layout stays fixed across resets and training seeds. `maze_seed`
controls geometry independently of environment noise and agent randomness.
By default the goal's shortest-path distance is `2 * (max(height, width) - 1)`,
capped by what the generated maze permits. An explicit `goal_distance` must be
attainable exactly. DQN, ICM, and RND derive their input sizes from the environment.

CLI overrides work for both training and scripted demos:

```powershell
python -m rltv.demo --maze branching --size 15 --maze-seed 17 --condition C --interactions 9
python -m rltv.demo --height 9 --width 15 --maze-seed 17
python -m rltv.train --config configs/dqn_pilot.json --maze branching --size 15 --maze-seed 17 --output results/dqn_15_new
```

For a custom maze, set `maze` to `custom` and supply `layout` as an array of
text rows, or use `--layout-file path/to/layout.txt`. Use `#` for walls, `.` for
floor, and exactly one each of `S`, `G`, and `T`. Rows must form a rectangular
grid with a closed wall boundary and every non-wall cell reachable from S.
Custom dimensions are derived from the rows. The generator keeps T off the
goal path; custom layouts give you responsibility for that experimental choice.
Goal reward, action rules, and the 8 by 8 noise patch remain the same for every
maze. Rendering and shortest-path checks support rectangular grids.

New run metadata saves the resolved layout, shape, observation size, shortest
goal/TV paths, and reachable cell count. Checkpoints reconstruct the same layout
from their saved environment configuration. Train a new model when changing
dimensions; checkpoints do not transfer between different observation sizes.

## Benchmark maze difficulty and runtime

```powershell
python -m rltv.benchmark_mazes --output results/maze_sizes_new
python -m rltv.benchmark_mazes --output results/maze_sizes_new --analyze-only
```

The default batch compares the classic 9 by 9 maze and branching 9/11/15/19
mazes, each with training seeds 401 and 402. It uses no-noise condition A and
the unchanged 25,000-step DQN pilot configuration. Runs execute sequentially.
Use `--sizes`, `--seeds`, `--maze-seed`, `--steps`, or `--config` to change another batch.
Its manifest freezes each configuration and resolved layout before training.

Outputs include `per_seed.csv`, `by_maze.csv`, `random_policy.csv`, learning/time
plots, and a layout gallery, plus all individual run logs, metrics, and policies.
Training time includes environment interaction, learning, and training logging;
evaluation is timed separately. Reported run wall time includes evaluation and
checkpoint/summary work, but not process startup or initial model construction.
A separate uniform-random reference uses 200 episodes per layout, independent
of training, to characterize exploration difficulty.

`first_80_step` is the first evaluation checkpoint reaching at least 80% success.
`sustained_80_step` is the first checkpoint after which all remaining observed
checkpoints reach that threshold; either can be missing. These sparse-checkpoint
measurements do not prove continuous success between evaluations. Training goal
discovery and final success are also reported, including unsuccessful runs.

See the [maze size benchmark record](experiments/maze_size_benchmark.md) for
results, runtime measurements, and interpretation. This compares one layout per
size, with growing goal distance and observation/network dimensions; it does not
isolate maze area as the sole cause of difficulty or runtime differences.

The [ICM size pilot](experiments/maze_curiosity_pilot.md) compares DQN and ICM
on the same 11×11/15×15 layouts, two seeds and 25,000-step budget. Regenerate
its matched tables and figure with:

```powershell
python experiments/analyze_maze_curiosity.py
```

The [larger study proposal](experiments/larger_noise_study_plan.md) specifies
66 runs across both sizes and all three methods, following readiness checks.
Prepare its six configurations and exact command manifest without training:

```powershell
python experiments/prepare_noise_study.py --output results/proposed_noise_study
```

The proposed final batch has not been launched. The preparer refuses to overwrite
an existing directory; choose a fresh output directory to regenerate it.

For the bounded 11×11 settings calibration (DQN and ICM beta 0.01/0.001,
two seeds, 100k steps), see the [calibration record](experiments/icm_settings_calibration.md):

```powershell
python experiments/run_icm_settings.py --output results/icm_settings_11 --workers 2
python experiments/run_icm_settings.py --output results/icm_settings_11 --analyze-only
```

This changes bonus strength while retaining a common exploration schedule and
training budget. The runner records all attempted configurations and failures;
its analysis includes success, training goal counts, coverage and timing.

The follow-up uses a 60k epsilon decay, changed equally for DQN and ICM:

```powershell
python experiments/run_icm_settings.py --output results/icm_settings_11_exploration --workers 2 --epsilon-decay 60000 --settings dqn icm_001
```

The [DQN](configs/dqn_branching_11_exploration.json) and
[ICM](configs/icm_branching_11_exploration.json) calibrated configurations retain
the 100k-step budget and the original ICM beta 0.01. They are condition-A pilot
settings; RND, 15×15 and noise-condition readiness still need checking.
