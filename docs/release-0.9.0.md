# verify2fmodel 0.9.0

We check how the [torch2fmodel 0.9.0 scorer](https://pypi.org/project/torch2fmodel/0.9.0/)
selects frames and computes the two features used by the AudioLabs calibration.
We provide the verifier as source alongside the [scorer source tag](https://github.com/turian/torch2fmodel/tree/v0.9.0). [The evidence and instructions](https://github.com/turian/verify2fmodel/tree/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0)
identify the input hashes, toolchains, controls and measured differences.

The [original wheel replay](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152536616022)
used [verifier revision ad8246a](https://github.com/turian/verify2fmodel/tree/ad8246a21c2c8f405012b760e1a99446313bfd60).
The matching release numbers help locate this evidence. The verifier snapshot also
includes later changes. We identify the tested product by its [archive hashes](https://github.com/turian/verify2fmodel/tree/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/checksums.sha256).

- On CPU, all 182 published SASSEC scores matched. Across 210 ODAQ trials
  the largest raw and clipped score errors were below 2.85 × 10⁻¹⁴ points.
- On the A100, final scores matched on the SASSEC cases. The detector made
  141 different branch decisions in a separate five-case comparison. The sustained
  samplewise gradient comparison failed on both CPU and A100.
- Rust and Lean cover selected discrete computations. The PyTorch evidence
  comes from numerical tests. Agreement does not establish perceptual validity.
  An empty analysis can report a perfect score with audible errors.

## Use the verifier

We distribute the source and the reviewed results on GitHub. The portable
checker reads JSONL from other implementations. With Rust 1.100.1 on a build
worker we can install just that command from the tag.

```sh
cargo install --git https://github.com/turian/verify2fmodel.git --tag v0.9.0 --locked --bin portable-check verify2fmodel
portable-check --help
```

See the [submission format](https://github.com/turian/verify2fmodel/blob/v0.9.0/verification/README.md)
for a passing input and deliberate failures. With Lean 4.36.0 we can add
the following dependency to a consumer's `lakefile.toml`, run `lake update`
and use `import Model`.

```toml
[[require]]
name = "verify2fmodel"
git = "https://github.com/turian/verify2fmodel.git"
rev = "v0.9.0"
```

To exercise the five-sample boundary from the source checkout, use Rust
1.100.1 and Lean 4.36.0. These commands require no recordings.

```sh
cargo test --offline --locked --manifest-path formal/rust/Cargo.toml --test boundaries
lake build Model
(cd results/torch2fmodel/0.9.0 && sha256sum --check record.sha256)
```
