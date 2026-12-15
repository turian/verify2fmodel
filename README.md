# verify2fmodel

We test the PyTorch 2f-model on audio recordings and prove a property of
a separate Rust implementation of its activity test.

- The 2f-model predicts how listeners would rate an audio estimate against
  a reference, such as a separated vocal against the isolated vocal track.
  Activity in the reference determines which intervals enter the score.
- We compare [torch2fmodel](https://github.com/turian/torch2fmodel) with
  McGill PQevalAudio Basic v1r0 at the level of frames, features and scores.
  The [Rust checker](#rust) reports the first differing field per case.
- A recording exercises a subset of the possible inputs. For all 2⁸⁰
  sequences of five signed 16-bit samples, we [prove in Lean](formal/aeneas/GateRefinement.lean)
  that the translation of our [Rust function](formal/rust/src/lib.rs#L51-L55)
  returns true exactly when the sum of absolute values exceeds 200.

The [proof](docs/omnibus.md#the-extracted-five-sample-gate) covers one
complete window. Decoding, partial windows, the search across windows
and the PyTorch implementation remain outside its scope.

## Use the verifier

### Rust

With Rust 1.100.1 we install the [v0.9.0 checker](https://github.com/turian/verify2fmodel/releases/tag/v0.9.0).
Save the [passing example](docs/omnibus.md#try-a-window-submission) as `results.jsonl`.

```sh
cargo install --git https://github.com/turian/verify2fmodel.git --tag v0.9.0 --locked --bin portable-check verify2fmodel
portable-check --results results.jsonl
```

The checker embeds expectations. For other implementations we use the matching
[input recipes](https://github.com/turian/verify2fmodel/blob/v0.9.0/verification/fixtures.json)
and [JSONL format](https://github.com/turian/verify2fmodel/blob/v0.9.0/verification/README.md#submit-observations).

### Lean

For Lean 4.36.0 we put `leanprover/lean4:v4.36.0` in `lean-toolchain` and
use this `lakefile.toml`. Existing projects need only the `[[require]]` table.

```toml
name = "consumer"

[[require]]
name = "verify2fmodel"
git = "https://github.com/turian/verify2fmodel.git"
rev = "v0.9.0"

[[lean_lib]]
name = "Check"
```

The [Check.lean examples](docs/omnibus.md#check-the-threshold-in-lean) use
`import Model` to evaluate the Lean specification at sums of 200 and 201.
We run `lake --keep-toolchain update` and `lake build Check`.

## Maintainer checks

With Rust, `bakery` and GitHub access, `make verify` reads the hosted
[boundary result](.github/workflows/boundaries.yml) for a clean checkout.
See the [release runbook](docs/release.md) and [research guide](docs/omnibus.md).

## What did we test?

**The [published torch2fmodel 0.9.0 wheel](https://pypi.org/project/torch2fmodel/0.9.0/) passed the CPU score comparisons**,
including [the full ODAQ comparison](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152536615932).
Strict CUDA branch and sustained gradient checks failed. We distinguish
this product evidence from qualification of the verifier source tag.

The [torch2fmodel 0.9.0 qualification record](https://github.com/turian/verify2fmodel/tree/v0.9.0/results/torch2fmodel/0.9.0)
links the source, both distribution hashes, test environments, numerical
differences and failures. We checked the two features used by the April 2020
AudioLabs regression against McGill PQevalAudio Basic v1r0. The remaining
PEAQ features, neural network, Objective Difference Grade and Advanced
model fall outside this study.

| Check | Evidence and limits |
| --- | --- |
| [Installed wheel](results/torch2fmodel/0.9.0/matrix.json) | On Linux x86-64, six Python and Torch environments each passed 26 tests and 37 examples. We observed different derivatives at the exact clipping endpoints on Torch 2.13 and 2.15. |
| [CPU scoring](results/torch2fmodel/0.9.0/evidence.json) | Both scalar and batch calls matched 182/182 SASSEC targets across 14 references. We checked 2,748 retained frames on six pairs. We separately tested five mono cases and a duplicated stereo control. |
| [Independent wheel replay](results/torch2fmodel/0.9.0/independent.json) | A synthetic stereo pair gave 64 reads, 63 retained frames and the expected features and score. An altered scorer failed. Restoring the original installation restored agreement. |
| [ODAQ v1 and BSU](results/torch2fmodel/0.9.0/odaq.json) | Across 210 trials, 194 distinct decoded pairs and 22 references we compared 121,191 retained frames. Raw and clipped CPU scores differed from McGill by at most 2.85 × 10⁻¹⁴ points. We used no listener ratings. |
| [A100 scoring and gradients](results/torch2fmodel/0.9.0/cuda.json) | All 182 published scores matched. In a separate five-case comparison, 141 detector decisions differed. Fixed-branch derivatives passed. On the sustained fixture the samplewise gradient comparison failed at 29,165 of 131,072 coordinates on CPU and 59,804 on A100. |
| [Rust and Lean](docs/omnibus.md#independent-statement-check) | Six kernel checks accepted the model statements for the five-sample magnitude bound and [reverse endpoint](formal/lean/ReverseEndpoint.lean). The [extracted Rust proof](docs/omnibus.md#the-extracted-five-sample-gate) covers the scalar gate. Regenerating a non-strict comparison changed the result at 200 and broke that proof. |

The [earlier ODAQ research study](https://github.com/turian/verify2fmodel/actions/runs/49491634987/attempts/1)
also passed against McGill v1r0 on a development wheel. Its CPU inventory
records the 22 references. Only the [product qualification](https://github.com/turian/torch2fmodel/issues/140)
connects the complete release checks to the two tested archives.

## Check another implementation

The [portable kit](verification/README.md) accepts JSONL from other
implementations. Its Rust comparator reports the first differing field,
with separate results for calibration, complete windows and historical
framing. Omitted stages remain unmeasured. The [implementation comparison](docs/comparison.md)
explains why matching rounded scores can hide different decisions.
We document [input provenance and reuse](docs/provenance.md) separately.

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

## Read the sources together

For a private audit we run [`./context --all`](context). It prints the reference
material first, then the verifier under review, with explicit boundaries, the
Git revision and file names. We can pipe stdout to `pbcopy` on macOS. The
character count goes to stderr.

We include every regular text file in the local Git HEAD archive with
`--repo`. New paths and extensions appear automatically. We list the path
and byte count for files containing a NUL byte or invalid UTF-8. We omit
symlinks, uncommitted edits and untracked files. We can add individual
references or use `--sources` for all of them.

```sh
./context --model --reference   # April 2020 calibration and McGill MATLAB
./context --study --comparisons # 2021 paper, audioeval-rs 2f and PyEvalAudio
./context --paper --standard    # Kabal v2 and ITU-R BS.1387-1
./context --repo --model --mcgill # Full verifier and selected sources
./context --pdf paper.pdf --all # Include our local copy of a paper
```

We transcribed the [adapted model](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams).
For [Kastner and Herre (2019)](https://doi.org/10.1109/WASPAA.2019.8937179)
we supply our own PDF. The [2021 study](https://arxiv.org/abs/2110.11438v1)
is a separate paper. For the [comparisons](docs/comparison.md) we include
the Rust 2f crate and its table generators. We include the eight modules
behind PyEvalAudio’s 2f entry point and its SASSEC notebook cells. We omit
saved outputs and audio. We check formulas against the typeset originals.

We compile the reader on first use with Make and the pinned Rust compiler.
We use Git, curl, tar, jq, shasum and, for PDF text, Poppler’s `pdftotext`. We check
SHA-256 on every read and cache downloads in `$XDG_CACHE_HOME/verify2fmodel`
(default `~/.cache/verify2fmodel`). We keep the output local and
respect each source’s terms.

## Citation and license

We cite the [verification suite](CITATION.cff) separately from the scorer we evaluate.
For an exact revision, run `make cite`
from the clean checkout used in the study.

<!-- citation:start -->
```bibtex
@software{turian_verify2fmodel,
  author = {Turian, Joseph},
  title = {{verify2fmodel}},
  version = {0.9.0},
  year = {2026},
  url = {https://github.com/turian/verify2fmodel}
}
```
<!-- citation:end -->

Our original code uses [Apache-2.0](LICENSE). Vendored verification code retains
its own license. See [third-party notices](THIRD_PARTY_NOTICES.md).
