# RLTV

Experiments on learnable versus random distractions in reinforcement learning.
The implementation provides a Gymnasium GridWorld, an extrinsic-only DQN
baseline, and DQN with ICM or RND. The [milestone](MILESTONE.md) describes the
curiosity study and remaining experimental scope.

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

The [ICM implementation](src/rltv/icm.py) has its own encoder (388 inputs, 128-unit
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
random target (388 inputs, one 128-unit ReLU hidden layer, 32 outputs) and an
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
