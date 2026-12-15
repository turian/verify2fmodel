# Independent installed-wheel replay

We ask whether an installed wheel reproduces one synthetic stereo pair on CPU
with Python 3.12.12, Torch 2.13.0+cpu and one Torch thread.
In the [0.9.0 public-format replay](https://github.com/turian/torch2fmodel/actions/runs/49532620603/job/152504757562)
we matched 64 ordered reads, 63 retained frames and both unrounded features.
The raw and clipped scores were both 57.23275430556345.
The product measured [182 SASSEC pairs over 14 references](https://github.com/turian/torch2fmodel/actions/runs/49532620603/job/152500789826)
in a separate job. Publication requires its own evidence.

## Find the matching receipt

The [product record](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7734228079)
identifies run 49532620603, attempt 1, artifact 16876596402 and verifier
[`ad8246a`](https://github.com/turian/verify2fmodel/commit/ad8246a21c2c8f405012b760e1a99446313bfd60).
We tested wheel SHA-256
`391fed8fa1bcb22439f8a30185ad85dbd3b9905523fa1c79abef211e6c847da3`.
The independent receipt SHA-256 was
`8dff7adb1d47a53a3187bc7df51a5fb9e67696b1e56e4f0bb7f3a9c3700ffb67`.
In the replay job's log or summary, we can recover the compact JSON line
with its archive identities, revisions, runtime, observations and controls.
We hash that UTF-8 line including its final LF to obtain `receipt_sha256`.

| Receipt mode | What we check |
| --- | --- |
| `development-control` | In verifier CI we build a pinned historical checkout with the [historical uv configuration](../../.github/producer-uv.toml), require the frozen wheel digest and exercise the replay. A PR receipt identifies its tested merge revision. |
| `private` | The product can rehearse on a branch. We check the caller's exact qualification bundle and use the candidate's own locked configuration. |
| `public` | We require the same handoff on `main` with public metadata. A change of archive bytes or verifier revision requires a separate receipt. |

The product pins [our workflow](../../.github/workflows/verify-candidate.yml)
to a commit and supplies `qualified-dist` in the same manual run.
We [check](bundle.py) the run, attempt, source, artifact ID, ZIP digest,
wheel and sdist digests, and the identity of the accompanying CPU evidence.
We install only the supplied wheel. The product checks its sdist build and
any later download from a package index separately.

## Why this pair distinguishes preroll

We [generate](observe.py) two 48 kHz stereo PCM16 signals with 65,536 samples
per channel. Only the test signal's left channel differs, at zero-based
samples 0 through 1,023. The first retained frame starts at sample 1,024.
The disturbance can affect the score only through earlier processing.
We leave a corresponding right-channel challenge unmeasured here.

We take the inclusive bounds, read coordinates, retained frames and two
unrounded model output variables from [McGill PQevalAudio Basic v1r0](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/PQevalAudio-v1r0.tar.gz)
under GNU Octave 8.4.0. The [original trace](https://github.com/turian/torch2fmodel/blob/d2d4c47459d6bdfa89e69b0896e426ee3c7f643e/experiments/first-slice/results/mcgill-trace-49228900211.json)
has SHA-256 `beae6287a96d0128e5c849b34eaed2bb09885395ba814ee3026ea59ae9764691`.
We apply the [April 2020 AudioLabs calibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
to those features for the expected raw score. This interior case leaves clipping inactive.

The [Rust checker](check.rs) requires exact WAV hashes, bounds, read offsets,
retained-relative indices and stored frame indices. We keep the cross-fixture
absolute tolerances of 1e−8 for AvgModDiff1B, 1e−9 for ADBB and 4e−8 for each
score. The adapter observes the public read plan separately from the waveform
calls to `features` and `score`. We run outside both checkouts, reject a missing
feature, reordered frames, a changed wheel digest and an installed scorer
that compares the reference to itself. After reinstalling the original wheel
we require byte-identical observations. [Scope and remaining work](https://github.com/turian/verify2fmodel/issues/7)

## Separate five-sample check

We use [four complete mono windows](gate.rs) to check the installed
`mcgill_frames` against the [frozen gate decisions](https://github.com/turian/verify2fmodel/issues/51).
Every frame list is empty, so we compare the inclusive bounds. We require
an inclusive threshold to change only the sum of 200 and absolute value
before widening to change only the sum of 32,768. We log this finite check
separately. The 0.9.0 stereo receipt above predates it.
