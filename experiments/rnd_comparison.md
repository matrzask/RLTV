# RND and the three method noise comparison

## Result

DQN + RND completes all ten matched runs: five conditions, training seeds 101
and 102, and 25,000 training steps per run. Every final policy achieves 50/50
greedy successes with the optimal 12-step goal path and zero distractor
interactions. An exact audit confirms that all ten saved RND targets equal their
independently reconstructed initial weights.

Learnable noise has a higher mean RND success-curve score than triggered random
noise (0.570 versus 0.495). The difference is +0.150 on seed 101 and zero on
seed 102. Random noise produces more training interactions in both seeds, but
interactions disappear in late training. This suggests an early training
difference worth investigating, without demonstrating a persistent noisy-TV trap.

![Three method learning curves](../results/three_method_comparison/comparison.png)

## Implementation and protocol

The [RND module](../src/rltv/rnd.py) uses a frozen random target with one 128-unit
ReLU hidden layer and 32 outputs, and an independent predictor with two 128-unit
ReLU hidden layers and 32 outputs. Both see the complete 388-element next
observation. Mean squared output error is both raw intrinsic reward and predictor
loss. Target gradients are disabled, the target remains in evaluation mode, and
only predictor parameters enter its optimizer. Its initialization stream leaves
the Q-network, exploration, and replay streams unchanged.

The [fixed settings](../configs/rnd_pilot.json) use beta 0.01, the same cumulative
uncentered RMS scaling as ICM, denominator floor 0.0001, and scaled-bonus cap 5.
Collection-time bonuses are computed before learning and stored in replay, not
recomputed on sampling. Predictor updates use the same replay minibatch and
schedule as DQN, with a separate Adam optimizer. Evaluation freezes curiosity,
normalization, and learning, and reports task outcomes only.

The same five conditions, maze, rewards, DQN architecture, optimizer settings,
exploration schedule, 25,000-step horizon, and training seed identifiers are used
as in the [DQN](noise_comparison.md) and [ICM](icm_comparison.md) batches. Evaluations
use 20 episodes at step zero and every 5,000 steps before the final checkpoint,
and 50 final episodes. Within each training seed, evaluation randomness is
independent of training and matched across conditions and methods.

The three-method pilot combines 30 runs and 750,000 training steps. Existing DQN
and ICM results are reused; the new RND batch contributes 250,000 steps. Separate
seed-201 feasibility runs in A/C/D add 75,000 steps outside the comparison. Their
final success is 100% in 12 steps, with success-curve areas 0.500/0.500/0.480.
Only one beta candidate was tried, with no tuning to enlarge a C-minus-D gap.

## Learning performance

Normalized success-curve area integrates greedy success against training steps
using the trapezoidal rule and divides by 25,000. Larger values mean better
success throughout training. Means weight the two training runs equally.

| Condition | DQN mean area | ICM mean area | RND seed 101 | RND seed 102 | RND mean area |
|---|---|---|---|---|---|
| A: no noise | 0.600 | 0.500 | 0.700 | 0.300 | 0.500 |
| B: persistent random | 0.780 | 0.650 | 0.600 | 0.730 | 0.665 |
| C: triggered learnable | 0.560 | 0.460 | 0.640 | 0.500 | 0.570 |
| D: triggered random | 0.555 | 0.460 | 0.490 | 0.500 | 0.495 |
| E: random pattern library | 0.620 | 0.355 | 0.530 | 0.410 | 0.470 |

All three methods achieve 100% final success in 12 steps in every run. RND has a
slightly higher observed mean area than DQN in C and a lower mean in the other
conditions; its mean exceeds ICM in B/C/D/E and equals it in A. These are pilot
descriptions, not established rankings.

The mean C-minus-D area contrast is +0.005 for DQN, zero for ICM, and +0.075 for
RND. RND's contrast minus DQN's contrast is +0.020 on seed 101 and +0.120 on seed
102, averaging +0.070. Final success contrasts are zero. More independent training
seeds are needed to determine whether the learning-curve contrast is reproducible.

## Distractor behavior and intrinsic rewards

Every final RND policy has zero valid interactions and zero proximity to the TV.
There are also zero valid interactions in completed episodes ending in the last
20% of training in all ten RND runs. Total valid interactions over completed
training episodes are:

| Condition | Seed 101 | Seed 102 |
|---|---|---|
| A | 143 | 113 |
| B | 218 | 189 |
| C | 185 | 111 |
| D | 329 | 348 |
| E | 159 | 190 |

D produces more interactions than C on each seed. Because D also introduces a
much larger observation support, these counts do not isolate transition
predictability. E provides the same finite library as C but random transitions;
its counts and learning scores also differ from C. Counts are behavioral outcomes
and were not forced to match.

Raw and scaled RND rewards decline from early to late training in every run.
Late non-trigger raw rewards are approximately 5e-8 in A, 1.4–1.5e-4 in B,
0.9–1.2e-5 in C/E, and 1.6e-5 in D. Late weighted non-trigger bonuses in C/D/E
are approximately 2–4e-5 per step. Equal beta and normalization rules do not imply
equal effective reward strength across curiosity methods: ICM's late weighted
bonuses in these runs are substantially larger.

No RND late window contains a trigger, so late trigger-bonus means are missing,
not zero. The first/last 20% windows each contain exactly 5,000 collection-time
transitions per run; diagnostic CSVs preserve raw/scaled means, scales, clipping
fractions, and group counts. No RND transition reaches the scaled-reward cap.
Predictor losses decrease while target outputs remain nonconstant across replay
observations. Frozen weights do not require variance to be constant when the
replay input distribution changes.

![RND collection time bonuses](../results/three_method_comparison/rnd_intrinsic.png)

## Controlled familiarity probe

The [probe](../src/rltv/probe_rnd.py) uses seeds 301–303, 1,000 predictor updates,
64 observations per batch, and 256 evaluation observations. Physical state is
fixed at the TV. C and E contain the identical balanced observation multiset at
every update, in ordered versus shuffled batches. D uses fresh independent
balanced random patches, with a separate held-out evaluation sample.

After 1,000 updates, C/E held-out bonuses are near floating-point precision
(approximately 2e-16 to 1e-15), whereas D's mean held-out bonus is 0.0001822.
All targets are checked unchanged before and after the probe.

This verifies that the finite library becomes familiar under either ordering.
It is a matched-exposure distillation check, not a claim that arbitrary online
ordering has no effect on stochastic optimization. RND predicts a deterministic
target mapping, so D's residual error at this budget is not an irreducible
transition-prediction error and may decrease with further generalization.

![RND familiarity probe](../results/rnd_probes/probe.png)

## Limits and remaining work

These are two-seed pilots on one maze and one fixed library. Repeated evaluation
episodes are not independent training replicates, and deterministic A episodes
follow the same trajectory. No significance or equivalence claim is warranted.
The modest beta, cumulative scaling, rapidly decaying RND bonuses, stale replay
rewards, and avoidance of triggered noise by final policies limit interpretation.

All three algorithms and their simple comparative experiments now exist. The
milestone's longer, predeclared study with at least three independent training
seeds in the primary conditions is still outstanding. Stronger claims about
noise sensitivity require that study and carefully chosen exposure/scale controls.

## Evidence and reproduction

- [RND batch manifest](../results/rnd_noise_comparison/manifest.json).
- [RND individual training runs](../results/rnd_noise_comparison/per_seed.csv).
- [Three-method means](../results/three_method_comparison/by_condition.csv).
- [Per-seed predictability contrasts](../results/three_method_comparison/primary_contrast.csv).
- [Exact saved-target audit](../results/three_method_comparison/rnd_target_audit.csv).
- [Raw/scaled reward windows](../results/three_method_comparison/intrinsic_windows.csv).
- [RND auxiliary windows](../results/three_method_comparison/rnd_auxiliary_windows.csv).
- [Probe results](../results/rnd_probes/final.csv).

With the project environment activated, use fresh directories:

```powershell
python -m rltv.probe_rnd --output results/rnd_probes_repeat
python -m rltv.compare --config configs/rnd_pilot.json --output results/rnd_noise_repeat --workers 2
python -m rltv.compare_methods --dqn results/noise_comparison --icm results/icm_noise_comparison --rnd results/rnd_noise_repeat --output results/three_methods_repeat
```

The local RND runs took approximately 72–79 seconds each, including evaluation,
with two worker processes and one PyTorch thread each. Wall times are local
feasibility measurements, not controlled cross-method compute benchmarks.
Resolved versions and seed streams are recorded per run; source was uncommitted.
Generated outputs are ignored by Git; this record preserves the principal results.

All 49 correctness tests pass, including frozen targets and optimizer membership,
familiar-observation learning, ordering invariance of the batch objective, exact
zero-beta baseline equivalence, frozen evaluation, reward/checkpoint round trips,
reproducibility, cross-method settings checks, and detection of a changed target
in the checkpoint audit. Loaded B/101 and D/102 policies also achieved 50/50
successes in 12 steps on the evaluation CLI's separate seed suite.
