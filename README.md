# verify2fmodel

We’re building a Rust and Lean verification suite for the **2f-model** and
the parts of PEAQ Basic that produce its two inputs. We want to pinpoint
where implementations diverge, even when they report the same rounded score.

We run the [boundary checks](.github/workflows/boundaries.yml) on hosted Linux.
From a clean checkout with Rust and `bakery` installed, `make verify` reads
the result for that commit. For reproduction and publication, use the
[release runbook](docs/release.md) and [research guide](docs/omnibus.md).

## Which run answers the question?

- **Can we reproduce the synthetic example?** The [installed-wheel replay](adapters/release/README.md)
  compares a stereo waveform with frozen original-driver observations and checks the archive digests.
- **What did we measure on ODAQ?** The [development study](https://github.com/turian/verify2fmodel/actions/runs/49491634987/attempts/1)
  covered 210 entries, 194 distinct pairs and 22 references. Its verdict belongs to that development wheel.
- **Which files can we publish?** The [product qualification](https://github.com/turian/torch2fmodel/issues/140)
  binds a separate full ODAQ replay, installation checks and the synthetic comparison to one build.
  The verifier's own CI cannot authorize publication.

## What has been tested?

We compare the April 2020 AudioLabs two-feature mapping with the historical
McGill Basic v1r0 driver. We name the publication-derived interpretation
separately wherever its frame choices differ. Our scope ends at the two input features and the score. The other PEAQ features, network, Objective Difference Grade and Advanced model are outside it. Each result belongs to the
artifact, input set and hardware in its linked record.

| Check | Evidence and limits |
| --- | --- |
| Rust and Lean, CPU | The verifier checked the Rust threshold and stereo-onset witnesses, rejected the inclusive-threshold mutation, and checked the five-sample PCM magnitude bound against a separately frozen Lean statement. The comparison rejected a weakened statement. These checks apply to the discrete models. [Hosted run](https://github.com/turian/verify2fmodel/actions/runs/49513976837/job/152435687630) |
| Extracted Rust, CPU | Charon and Aeneas extracted the Rust five-sample PCM16 gate. Lean checked its equality with the independent magnitude predicate and a regenerated wrong-threshold control exposed the equality case. This covers the scalar gate. [Merged extraction replay](https://github.com/turian/verify2fmodel/actions/runs/49517757849) · [Reproduction instructions](docs/omnibus.md#the-extracted-five-sample-gate) |
| CPU forward, development wheel | The product reproduced all 182 SASSEC scores across 14 references, on CPU. The independent verifier's synthetic PR control reproduced 64 reads, 63 retained frames and both unrounded features. New release bytes need their own receipt. [Corpus and wheel digests](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7727091275) · [Independent synthetic replay](https://github.com/turian/verify2fmodel/issues/7#issuecomment-7731039436) |
| CPU backward, product study | The installed-wheel study matched directional derivatives on fixed branches and gradients through a carried state. Scalar and batched forward scores agreed on a sustained fixture whose raw gradients differed at 41,495 of 131,072 coordinates. The failing count varied between CPU runs. Training utility remains unmeasured. [Gradient measurements](https://github.com/turian/torch2fmodel/issues/144#issuecomment-7731137501) |
| CUDA forward and backward, historical product build | An A100 run matched 182 forward scores. The asymmetric fixture passed the scalar/batch gradient comparison. On the sustained fixture the raw gradient exceeded tolerance at 59,804 of 131,072 coordinates despite identical forward scores. A new wheel or GPU requires its own receipt. [A100 configuration and results](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929) · [Candidate CUDA work](https://github.com/turian/torch2fmodel/pull/222) |
| ODAQ waveform replication, CPU | The noncommercial study specifies 210 trial entries, a four-pair original-driver pilot, and an optional comparison on all 194 distinct decoded pairs. The wheel-only installation passed. The routine verifier workflow separately passed its [offline controls](https://github.com/turian/verify2fmodel/actions/runs/49513976837/job/152435687630). We have no completed full-corpus verdict for a release candidate. [Wheel-only run](https://github.com/turian/verify2fmodel/actions/runs/49507510524) · [Study record](https://github.com/turian/verify2fmodel/issues/30) · [Candidate gate](https://github.com/turian/verify2fmodel/issues/54) |

## Why the intermediate values matter

A frame can initialize filter memory even when it contributes nothing
directly to the final averages. Dropping it before filtering changes the
state seen by later frames. Our comparisons distinguish reads, state
updates, retained frames and averaging eligibility.

The [PyTorch package](https://github.com/turian/torch2fmodel/issues/138) has its own release process. Its scoring
runtime stays independent of this suite. A proof about selected Rust
semantics does not verify the PyTorch kernels. Numerical replication alone
establishes no claim about listener preference or training effectiveness.

[Research guide](docs/omnibus.md) · [All issues](https://github.com/turian/verify2fmodel/issues) · [Product evidence record](https://github.com/turian/torch2fmodel/issues/141)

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
