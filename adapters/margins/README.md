# Six-pair branch margins

We ask how close the **recorded** McGill v1r0 Basic decisions came to
changing. We use the [six-pair corpus manifest](https://github.com/turian/torch2fmodel/blob/bf981afc7336bdd32d0acafd50b7644786ef12f1/experiments/six-pairs/inputs.json)
for pair order and WAV hashes. We check the [recorded observer and original reducer](https://github.com/turian/torch2fmodel/actions/runs/49228900211/job/151447896520)
feature words against each other and the historical arm of the
[ordered reducer capture](https://github.com/turian/torch2fmodel/actions/runs/49285579125/job/151639243754).
The latter includes some rows observed only under an earlier start.
We check their positions and exclude them from the historical comparisons.

## Hosted replay

From the verifier root on hosted Linux we run
`cargo run --locked --bin margins -- --pinned`. We read five size-limited
files at one revision, verify the [Git blob IDs](records.rs) and require
six ordered pairs and 2,748 retained frames. We fetch no audio or scoring
software. With an existing product checkout we use
`--checkout /absolute/path/to/torch2fmodel` in place of `--pinned`.
With no arguments we run synthetic controls only. We use the pinned Rust
toolchain, Git for blob IDs and curl for downloads. We write no trace files.

## Can we recover the features from the preceding stage?

We [replay the reducers](replay.rs) in frame order from the captured
modulation values, weights, pooled probability and disturbance steps.
We take the mean of the two channel-weighted means starting at absolute
frame 24 or the first retained frame, whichever comes later. ADB includes
every retained frame with probability strictly above one half, including
detections with zero steps.

We compare both features against the original reducer's binary64 words
and the calibrated scores against the [historical score record](https://github.com/turian/torch2fmodel/blob/bf981afc7336bdd32d0acafd50b7644786ef12f1/experiments/first-slice/results/sassec-start-49235425984.json).
We report exact matches and maximum absolute and representable-step
distances. We require exact ordered modulation arithmetic, allow one
binary64 step for ADB's library logarithm and allow 1e-12 score points
for its propagation through the calibration on these six cases.
These limits concern replay from identical operands. They do not apply
to the waveform comparison. A synthetic tie distinguishes inclusive
detection because none of the archived probabilities is exactly 0.5.

## Reading the six rows

Pair numbers and absolute 1,024-sample frames start at zero. On **every**
retained frame we check the pooled probability Pc against 0.5. Only
`Pc > 0.5` contributes to ADB. We count exact ties separately and give
the first such frame. For the nearest nonzero distance on each side
we report `k@frame`, with the first frame winning equal distances.
A dash means no observation on that side. The distance in binary64
lies in [2^k, 2^(k+1)). It is the **rounded** `|Pc - 0.5|`: binary64 values
just below 0.5 are 2⁻⁵⁴ apart, so for every `Pc ≤ 2⁻⁵⁵` the subtraction
rounds to 0.5 and the row shares bucket −1 with `Pc = 0`. The replay requires
its six rows to equal those [recorded here](records.rs). We use the same buckets for `d0` and `d100`,
in score points, from the archived AudioLabs raw calibration to each
clipping endpoint. Equality appears as `tie`.

We count only positive Pc distances at most 1e-10 in `near_pc` and flag raw
distances at most 4e-8 points from either endpoint (`near_clip`).
We use these [CPU replay budgets](https://github.com/turian/torch2fmodel/blob/bf981afc7336bdd32d0acafd50b7644786ef12f1/experiments/first-slice/waveform/preregistration.md)
to prioritize further checks. They supply no bound on a new implementation.
We rerun neither the WAVs nor a candidate wheel. Ties and close calls
warrant exact decision comparisons even if the final score agrees.

We exercise [detector controls](https://github.com/turian/torch2fmodel/issues/123)
on synthetic values. One binary64 step below 0.5, the escape probability
satisfies `escape < 0.5` but the rounded `1 - escape` equals 0.5.
For a negative fractional difference, taking the floor before the absolute
value can change the step count. Taking the floor **after** the absolute
value agrees with the magnitude of truncation toward zero.

The six records omit the signed differences, temporal maxima, per-band
winner sets, modulation differences and grouping inputs needed to measure
those margins. We leave them [unmeasured](https://github.com/turian/verify2fmodel/issues/8).
We draw no conclusion about [gradients](https://github.com/turian/torch2fmodel/issues/144)
from forward margins.
