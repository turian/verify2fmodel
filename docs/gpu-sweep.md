# Which GPU observations cover the proposed wheel?

We check the [shared architecture list](../scripts/gpu-matrix.yaml) against
independently pinned evidence. A claimed device name alone cannot establish
coverage. We require the recorded name and compute capability and replay the
product's existing checks on the actual observations. The architecture
comparison is one part of the [release matrix](https://github.com/turian/verify2fmodel/issues/239).

## What does the wheel declare?

For new candidates we check the static inventory against a separately
reviewed digest. We read the same bytes as the full sweep.

```sh
cargo run --locked --bin release -- verify-gpu-wheel "$WHEEL" "$WHEEL_SHA256"
```

We require the exact module list of the reviewed version (`_compile.py`
ships from 0.9.7 on, `experimental.py` only from 0.9.7 to 0.9.9), empty typing marker, metadata filenames
and the canonical `torch2fmodel/gpu-capabilities.json` document.
The [source scan](../scripts/gpu_sweep/capabilities.rs) checks
the base tier and rejects any CUDA kernel definition.
We reject extra files and recognized kernel or loader markers in other
modules. This lexical check can miss dynamically constructed code. It
cannot establish what PyTorch loads at runtime or replace package integrity
checks. A successful standalone scan establishes only the static inventory.

## Replay a historical example

The archived 0.9.5 summaries predate the observer. We keep their reader for
this example only.

We use an isolated directory on a build worker and set `WHEEL` to the
[0.9.5 wheel](https://pypi.org/project/torch2fmodel/0.9.5/#files).
The [example index](../verification/gpu-sweep-example.json) identifies
the exact inputs. This example deliberately exits 1.

```sh
work=$(mktemp -d)
cp verification/gpu-sweep-example.json "$work/sweep.json"
cp results/torch2fmodel/0.9.5/cuda.json results/torch2fmodel/0.9.5/qualification.json "$work/"
cargo run --locked --bin release -- verify-gpu-sweep "$work" cdee8c496f0424d5a41d34ef6069c3e665afaa860ae383c685a4ddac4d817b64 "$WHEEL"
```

The [eight configurations](../results/torch2fmodel/0.9.5/cuda.json)
reproduce the known gradient and branch disagreements. The result is
**FAIL** despite complete device coverage.

Provide exactly `qualification.json` and `cuda.json`. We bind their
original bytes to the index, check the wheel digest and use the
[CUDA reader](../scripts/cuda_matrix.rs) for the complete measured runtime
profiles, source revision, score and gradient comparisons and two-GPU test.
That reader requires all eight profiles including B300 and permits no
device substitutions. Its stricter rules take precedence. These files
contain aggregate observations. We cannot establish the observer revision
from them, so `observer_commit` must be null or absent. The comparison
does not replay individual samples or establish two-L40S isolation.

## Observe a wheel on each device

The [torch2fmodel observer](https://github.com/turian/torch2fmodel/blob/f9f3e88872d87070956e48bc159e31147f8d7a89/experiments/verification/observe_gpu_sweep.py)
runs outside the installed package. We give it inputs only: three one-second
cases at 48 kHz (added noise, a two-sample average and an identical pair),
each with a reference, a degraded signal and a gradient direction. The
samples are dyadic, so no platform math library takes part.

```sh
cargo run --locked --bin release -- gpu-sweep-inputs > inputs.f32
python -I "$OBSERVER/observe_gpu_sweep.py" "$WHEEL" < inputs.f32 > "$SKU.json"
```

It reports the raw and clipped scores, both features, the retained frame
count and the gradient of the raw score along the direction, on the CPU and
on the CUDA device, one case at a time and as a reversed batch. We set
`observer_commit` to `f9f3e88872d87070956e48bc159e31147f8d7a89` and pin
each `SKU.json` in `files`. A missing or different revision blocks the check.

The [reader](../scripts/gpu_sweep/scores.rs) computes every verdict from
those numbers:

- each raw score equals our own evaluation of the published calibration on
  the reported features, and the clipped score is its clamp to 0 to 100;
- the identical pair has zero features, and the degraded pairs stay distinct
  from it;
- every call agrees with the CPU single call within `4e-8` for scores,
  `1e-8` for the modulation difference, `1e-9` for ADB and
  `1e-10 + 1e-6 |slope|` for the directional gradient, with equal frame counts.

The requested device comes from the filename, and the recorded name and
compute capability must match it. The reader also prints whether
`libnvrtc` was mapped. A mapping does not show that the scorer used it.

These checks cannot detect a score that is wrong in the same way on the CPU
and on CUDA while it still obeys the calibration. Reference parity stays with
the release matrix's other jobs. The observer also reports its own numbers,
so the index pin cannot prove that they were measured.

### One-device rehearsal

The [T4 record](../verification/gpu-sweep-rehearsal/T4.json) comes from the
observer above on the published 0.9.6 wheel with PyTorch 2.13.0+cu126. The
reader accepts it as one device, and the matrix stays **BLOCKED** because the
other devices have no evidence. `libnvrtc` was already mapped before we
scored anything.

## Check two L40S devices

A sweep may also pin `L40S-2.json`: the `ISOLATION` JSON printed by the
[torch2fmodel isolation probe](https://github.com/turian/torch2fmodel/blob/cd4a7f10062df3f80d324ef8402ac6cecd580112/experiments/cuda/modal_isolation.py).
We accept it only when the recorded probe revision is
`cd4a7f10062df3f80d324ef8402ac6cecd580112`, so we launch the probe with that
revision as `--probe`. The [reader](../scripts/gpu_sweep/isolation.rs) requires:

- the pinned wheel, the cu130 runtime and two distinct L40S devices;
- all seven measurements in the probe's order;
- on the peer device, unchanged allocation count, live bytes, reserved bytes and
  cuFFT plan count, and on the target a new allocation and plan;
- the other device current at each call, apart from the checkpoint replay;
- bit-equal scores and equal gradient digests in every measurement, with both
  active lanes inside the clamp and the silent pair at 100;
- at least 18 passing tests and the rejected stray allocation, as reported.

The probe reports these numbers itself. We see no raw gradient, only its digest,
and we do not check the scores against a reference or the release commit that
supplied the tests. We have no archived record from a real run of this probe.
The reader's controls use a synthetic record laid out as the probe prints it.
The release gate separately reads a summary of the same probe, described in the
[release guide](release.md).

## How to interpret a new result

Use the SHA-256 of an independently reviewed `sweep.json` from the approval
record. A sidecar supplied by the worker cannot authenticate its own run.
We check the exact wheel and attachment bytes against that index, reject
duplicate keys and accept only the product-specific files above. The
index establishes byte identity relative to the supplied pin. It cannot
authenticate a worker or prove execution.

The shared policy requires seven distinct architectures. It allows the
listed A100 and H100 substitutions with warnings. A missing advisory B300
is a warning where the product reader permits it. We still check every
submitted B300 observation.

- An observed failure exits 1. Missing, unreadable or inconsistent evidence
  blocks the check with exit 2.
- Appending `--observations-only` limits the check to the evidence above.
  Only this scoped check can exit 0. We never use it to authorize publication.
- Full verification remains **BLOCKED** even after a successful partial
  replay. We scan the pinned wheel after complete architecture coverage.
  We still need the shared run receipt, L40S ODAQ and sanitizer results, an
  `L40S-2.json` record when the sweep has none, the old-runtime job and the
  driver-580 controls. We accept
  no reuse claim. A PyPI reinstall and periodic monitoring remain separate.

We exercise the reader and its negative controls with
`cargo test --locked --bin release gpu_sweep`.
