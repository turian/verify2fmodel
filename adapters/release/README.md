# Independent release-wheel replay

We test the bytes handed from the product's qualification job to its publisher. The product
pins this verifier workflow to a commit. We authenticate the Actions run, attempt and artifact,
check its ZIP digest, check both distribution digests against the producer's inputs, and use
the supplied wheel in a separate environment. We check the sdist's identity by digest.
The product's packaging gate owns building and running its sdist. The published-index download
and the 182-pair product checks have separate evidence.

We recreate two 65,536-sample stereo PCM16 waveforms. The test-only disturbance occurs before the
first retained frame; its contribution to the final score requires processing the earlier audio.
Our expected bounds, ordered reads, retained frames and two unrounded features come from the
original McGill Basic driver on GNU Octave 8.4.0. The raw score applies the April 2020 calibration
to those historical features. The expected clipped score is interior. The trace's SHA-256 is
`beae6287a96d0128e5c849b34eaed2bb09885395ba814ee3026ea59ae9764691`.
[Original observations and generator revision](https://github.com/turian/torch2fmodel/blob/d2d4c47459d6bdfa89e69b0896e426ee3c7f643e/experiments/first-slice/results/mcgill-trace-49228900211.json)

We compare input WAV hashes, all 64 pairs of read offsets, the retained-relative indices and
all 63 stored frame indices exactly. We use absolute tolerances of 1e−8 for AvgModDiff1B,
1e−9 for ADBB and 4e−8 for each score. A Python adapter calls the installed public CPU APIs
from outside both checkouts. A separate Rust executable owns the expectations. We require
diagnostic failures for a missing feature, changed frame order, changed wheel hash and an
installed wheel that scores the reference against itself. We restore the original wheel and
require identical observations. The reported schedule is the public read plan; the two MOVs
and scores exercise the composed waveform entry points.

The product calls [the reusable workflow](../../.github/workflows/verify-candidate.yml) in
the same run after uploading `qualified-dist`, using read-only Actions and contents permissions.
The job checks out the verifier at its own immutable workflow revision. Its log and summary
contain a compact JSON receipt naming the archives, revisions, runtime and observations.
We hash the UTF-8 JSON line including its final LF and return `receipt_sha256`.
Verifier PR checks exercise the same replay on an already pinned development wheel.
[Scope of the release check](https://github.com/turian/verify2fmodel/issues/7)
