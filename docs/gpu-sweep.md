# Which GPU observations cover the proposed wheel?

We check the [shared architecture list](../scripts/gpu-matrix.yaml) against
independently pinned evidence. A claimed device name alone cannot establish
coverage. We require the recorded name and compute capability and replay the
product's existing checks on the actual observations. The architecture
comparison is one part of the [release matrix](https://github.com/turian/verify2fmodel/issues/239).

## Replay a historical example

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
profiles, source revision, score and gradient comparisons and two-L4 test.
That reader requires all eight profiles including B300 and permits no
device substitutions. Its stricter rules take precedence. These files
contain aggregate observations. We cannot establish the observer revision
from them, so `observer_commit` must be null or absent. The comparison
does not replay individual samples or establish two-L40S isolation.

## How to interpret a new result

Use the SHA-256 of an independently reviewed `sweep.json` from the approval
record. A sidecar supplied by the worker cannot authenticate its own run.
We check the exact wheel and attachment bytes against that index, reject
duplicate keys and accept only the product-specific files above. The
index establishes byte identity relative to the supplied pin. It cannot
authenticate a worker, inspect wheel contents or prove execution.

The shared policy requires seven distinct architectures. It allows the
listed A100 and H100 substitutions with warnings. A missing advisory B300
is a warning where the product reader permits it. We still check every
submitted B300 observation.

- An observed failure exits 1. Missing, unreadable or inconsistent evidence
  blocks the check with exit 2.
- Appending `--observations-only` limits the check to the evidence above.
  Only this scoped check can exit 0. We never use it to authorize publication.
- Full verification remains **BLOCKED** even after a successful partial
  replay. We still need the shared run receipt, wheel capability and kernel
  inventory checks, the L40S ODAQ and sanitizer results, dual-L40S
  isolation, the old-runtime job and the driver-580 controls. We accept
  no reuse claim. A PyPI reinstall and periodic monitoring remain separate.

We exercise the reader and its negative controls with
`cargo test --locked --bin release gpu_sweep`.
