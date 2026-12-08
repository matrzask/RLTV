# ICM implementation and matched noise experiments

## Result

DQN + ICM completes all ten matched runs: five conditions, training seeds 101 and
102, and 25,000 training steps per run. Every final policy achieves 50/50 greedy
successes with the optimal 12-step goal path, and zero distractor interactions.
Mean learning-curve performance is lower than the extrinsic-only baseline in
every condition. Learnable and random triggered noise have identical mean ICM
success-curve area, with opposite rankings across seeds. This pilot does not
demonstrate a persistent noisy-TV trap at the chosen bonus strength.

![DQN versus DQN plus ICM](../results/dqn_vs_icm/comparison.png)

## Implementation and fixed protocol

The [ICM module](../src/rltv/icm.py) has a separate 388-to-128-to-32 feature encoder,
an inverse action classifier, and an action-conditioned forward predictor. The
inverse loss trains the encoder; forward-model input features and target features
are detached. Its loss is 80% inverse cross entropy plus 20% forward loss. The
raw bonus is half the mean squared next-feature prediction error, averaged over
32 features. This is an explicit ICM variant on the shared DQN backbone.

The [fixed configuration](../configs/icm_pilot.json) uses beta 0.01, uncentered
cumulative RMS scaling with a 0.0001 floor, and a scaled bonus cap of 5. Raw
bonuses are measured before learning updates, then scaled and stored in replay
alongside the extrinsic reward. Curiosity uses the same replay minibatch and
update schedule as DQN, with an independent Adam optimizer. Replay bonuses are
not recomputed, so stale collection-time bonuses remain a limitation.

All DQN, maze, reward, episode-limit, exploration, seed, and evaluation settings
match the [baseline batch](noise_comparison.md). Q-network initialization and
exploration/replay seed streams are preserved; ICM receives an additional stream.
Evaluation is greedy, extrinsic-only, and freezes all learning and normalization.
Each intermediate checkpoint uses 20 episodes; the final checkpoint uses 50.
The method comparison checks that shared configurations and seed lists match.

Policy checkpoints preserve Q-network weights, ICM weights, and reward-scaling
statistics. They support frozen evaluation and inspection, not exact resumption.

## Feasibility checks and controlled probes

Only one beta candidate was tried. Before the matched batch, seed 201 ran A/C/D
for 25,000 steps each with the same configuration. All three reached 50/50 final
successes in 12 steps, with finite losses; their success-curve areas were 0.500,
0.470, and 0.520. No settings were selected to enlarge a C-versus-D difference.
These extra 75,000 steps are excluded from the matched comparison's 250,000 steps.

The [controlled probe](../src/rltv/probe_icm.py) uses three independent seeds
(301–303), 1,024 training transitions and 256 held-out transitions per condition,
and 1,000 auxiliary updates of batch size 64. Every transition is a scripted valid
interaction at the distractor, with identical current-pattern inputs across C/D/E
and independent next-pattern draws for validation. A separate direct pixel
predictor checks predictability independently of ICM features.

| Condition | Mean held-out pixel MSE | Mean raw ICM bonus after 1,000 updates |
|---|---|---|
| C: triggered learnable | 0.000059 | 0.001380 |
| D: triggered random | 0.251587 | 0.001808 |
| E: random pattern library | 0.215040 | 0.001416 |

The direct predictor learns C while retaining substantial error on D/E. ICM's
errors are much closer across conditions. The probe's constant action makes its
inverse task trivial (100% inverse accuracy), so these results cannot by
themselves establish that ICM learns useful action features or suppresses noise
during policy learning. Feature variance remains nonzero in this probe; a low
bonus alone is not evidence of representation collapse.

![Equal-exposure probe](../results/icm_probes/probe.png)

## Matched task performance

Success-curve area is trapezoidal area under greedy success versus training steps,
divided by the common 25,000-step horizon. Condition means weight training seeds
equally. All final successes are 100% in both methods and every condition.

| Condition | DQN mean area | ICM seed 101 | ICM seed 102 | ICM mean area | ICM minus DQN |
|---|---|---|---|---|---|
| A: no noise | 0.600 | 0.500 | 0.500 | 0.500 | -0.100 |
| B: persistent random | 0.780 | 0.540 | 0.760 | 0.650 | -0.130 |
| C: triggered learnable | 0.560 | 0.620 | 0.300 | 0.460 | -0.100 |
| D: triggered random | 0.555 | 0.580 | 0.340 | 0.460 | -0.095 |
| E: random pattern library | 0.620 | 0.410 | 0.300 | 0.355 | -0.265 |

ICM's C-minus-D area contrast is +0.040 on seed 101 and -0.040 on seed 102,
averaging zero. DQN's corresponding mean is +0.005. The mean difference between
the methods' C-minus-D contrasts is therefore -0.005. Final success contrasts
are zero throughout. These two-seed descriptive results do not support a
directional effect of transition predictability on goal learning in this setup.

## Behavior and intrinsic reward diagnostics

Every final ICM policy has zero valid interactions and zero proximity to the TV.
Late training has one valid interaction in B/101 and one in C/102, and zero in
the other eight runs. These are isolated interactions, not persistent triggering.
Total valid interactions over completed training episodes were:

| Condition | Seed 101 | Seed 102 |
|---|---|---|
| A | 184 | 135 |
| B | 193 | 179 |
| C | 273 | 240 |
| D | 164 | 240 |
| E | 217 | 236 |

Collection-time bonuses are logged for every transition, including unfinished
episodes. The first/last 20% diagnostic windows each contain 5,000 transitions
per run. Trigger/non-trigger groups are separated, and groups with no triggers
have missing reward means. Most late trigger groups are empty, so a late
trigger-reward decay comparison cannot be estimated from these trajectories.

Raw non-trigger rewards increase between early and late windows, while their
scaled values decrease in every run. The learned feature representation and its
scale change during training, and the cumulative RMS denominator grows. Raw and
scaled curves must therefore be interpreted separately; this is not evidence
that the raw forward prediction task has converged. Late minibatch inverse
accuracy is approximately 77–81%, with nonzero feature variance. Forward losses
also remain nonzero. Full diagnostics are retained rather than requiring
monotonically decreasing curiosity losses.

![Collection-time intrinsic rewards](../results/dqn_vs_icm/intrinsic.png)

## Interpretation and limits

At beta 0.01, ICM changes learning trajectories but does not cause persistent
distractor seeking. The lower learning-curve score also occurs in A, so the
observed learning cost cannot be attributed solely to unpredictable noise. E's
larger observed cost merits further investigation but does not establish a
mechanism with only two seeds.

This is a pilot on one small maze and one fixed pattern library, with a modest
bonus coefficient, replayed stale bonuses, and a nonstationary feature target.
Final policies largely avoid triggered noise. Stronger bonuses, more exposure,
different representations, or longer horizons could produce other outcomes.
No significance, equivalence, or general ICM robustness claim is warranted.
RND and the milestone's final multi-seed study remain outstanding.

## Evidence and reproduction

- [ICM batch manifest](../results/icm_noise_comparison/manifest.json).
- [ICM individual seed metrics](../results/icm_noise_comparison/per_seed.csv).
- [Combined method metrics](../results/dqn_vs_icm/by_condition.csv).
- [Per-seed predictability contrasts](../results/dqn_vs_icm/primary_contrast.csv).
- [Raw/scaled reward windows and counts](../results/dqn_vs_icm/intrinsic_windows.csv).
- [Auxiliary diagnostic windows](../results/dqn_vs_icm/auxiliary_windows.csv).
- [Probe results](../results/icm_probes/final.csv).

With the project environment activated, use fresh output directories:

```powershell
python -m rltv.probe_icm --output results/icm_probes_repeat
python -m rltv.compare --config configs/icm_pilot.json --output results/icm_noise_repeat --workers 2
python -m rltv.compare_methods --dqn results/noise_comparison --icm results/icm_noise_repeat --output results/dqn_vs_icm_repeat
```

The main ICM runs used approximately 31–34 seconds each on this local CPU setup,
including evaluation, with two worker processes and one PyTorch thread each.
Software versions match the baseline batch. Source files were uncommitted; run
metadata preserves resolved settings, seed streams, versions, and dirty status.
Generated outputs are ignored by Git; this record preserves the principal results.

The correctness suite passes 38 tests, including reward definitions, encoder
gradient routing, controlled inverse/forward learning, normalization, replay
storage, frozen evaluation, ICM checkpoint round trips, exact short-run
reproducibility, and a zero-beta check that exactly reproduces baseline learning.
