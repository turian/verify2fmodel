# verify2fmodel

We’re building a Rust and Lean verification suite for the **2f-model** and
the parts of PEAQ Basic that produce its two inputs. We want to pinpoint
where implementations diverge, even when they report the same rounded score.

The [verification roadmap](https://github.com/turian/verify2fmodel/issues/1) tracks the first
[0.9.0 milestone](https://github.com/turian/verify2fmodel/milestone/1).
The existing experiments and proofs live in the
[original research tree](https://github.com/turian-2027/2f-model/tree/008de9ea6da4a4afdd303e5996e224ace29841c0/experiments).
Our [boundary replay](.github/workflows/boundaries.yml) checks a pinned Rust
scanner and a separate Lean specification on GitHub-hosted Linux. We test
the strict activity threshold and a stereo onset discontinuity, then change
one comparison to confirm that the equality case fails. Our [extraction replay](docs/omnibus.md#the-extracted-five-sample-gate)
connects the complete five-sample decision to the independent predicate.
We also [replay a synthetic stereo waveform against an installed wheel](adapters/release/README.md).
The remaining scanners require separate checks.

## What we check

We follow the signal from reference-based activity detection through frame
selection, filtering and the two features, AvgModDiff1B and ADBB. We then
check the April 2020 AudioLabs regression before and after clipping.

| Evidence | Scope |
| --- | --- |
| [Rust and Lean](https://github.com/turian/verify2fmodel/issues/4) | Selected discrete algorithms, independent statements and the assumptions connecting extracted code to those statements |
| [Portable fixtures](https://github.com/turian/verify2fmodel/issues/6) | Reproducible inputs, intermediate values, decisions and negative controls |
| [Installed wheel replay](https://github.com/turian/verify2fmodel/issues/7) | Numerical comparisons of a particular torch2fmodel artifact on a declared set of inputs and devices |

We distinguish historical McGill PQevalAudio Basic v1r0 behavior from the
publication-derived reading. The other PEAQ features, network, Objective
Difference Grade and Advanced model are outside this project’s scope.

## Why the intermediate values matter

A frame can initialize filter memory even when it contributes nothing
directly to the final averages. Dropping it before filtering changes the
state seen by later frames. Our comparisons distinguish reads, state
updates, retained frames and averaging eligibility.

The [PyTorch package](https://github.com/turian-2027/2f-model/issues/138) has its own release process. Its scoring
runtime stays independent of this suite. A proof about selected Rust
semantics does not verify the PyTorch kernels. Numerical replication alone
establishes no claim about listener preference or training effectiveness.

[Research guide](docs/omnibus.md) · [All issues](https://github.com/turian/verify2fmodel/issues) · [Product evidence record](https://github.com/turian-2027/2f-model/issues/141)

## Citation and license

We cite the [verification suite](CITATION.cff) separately from the scorer we evaluate.
For an exact revision, run `uv run --script scripts/citation.py --bibtex`
from the clean checkout used in the study.

<!-- citation:start -->
```bibtex
@software{turian_verify2fmodel,
  author = {Turian, Joseph},
  title = {{verify2fmodel}},
  note = {Development snapshot},
  url = {https://github.com/turian/verify2fmodel}
}
```
<!-- citation:end -->

Our original code uses [Apache-2.0](LICENSE). Vendored verification code retains
its own license. See [third-party notices](THIRD_PARTY_NOTICES.md).
