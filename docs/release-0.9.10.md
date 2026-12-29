# verify2fmodel 0.9.10

We use this release with [torch2fmodel 0.9.10](https://github.com/turian/torch2fmodel/releases/tag/v0.9.10). torch2fmodel keeps the scores and the ordinary gradients of 0.9.9 and [removes its experimental straight-through gradient](https://github.com/turian/torch2fmodel/pull/742). The [qualification record](../results/torch2fmodel/0.9.10/README.md) gives the CPU results and the CUDA comparisons, which all eight GPUs pass.

## Use the verifier

We keep the v1 JSONL format and the [fixture set](../verification/fixtures.json) of 0.9.7 to 0.9.9, with eight calibration, six window and fifteen historical boundary cases. A submission that is complete for any of them is complete for 0.9.10. We submit all rows for each requested stage. For older submissions we use the [0.9.6 checker and recipes](https://github.com/turian/verify2fmodel/blob/v0.9.6/docs/release-0.9.6.md#use-the-verifier) with two window cases, or the [original ones](https://github.com/turian/verify2fmodel/blob/v0.9.0/docs/release-0.9.0.md#use-the-verifier) with two, two and five cases respectively.

With Rust 1.100.1 we save the [window example](omnibus.md#try-a-window-submission) as `results.jsonl` and run the following commands.

```sh
cargo install --git https://github.com/turian/verify2fmodel.git --tag v0.9.10 --locked --bin portable-check verify2fmodel
portable-check --results results.jsonl
```

With Lean 4.36.0 we add this dependency to `lakefile.toml`, run `lake --keep-toolchain update` and use `import Model` to [check the threshold](omnibus.md#check-the-threshold-in-lean).

```toml
[[require]]
name = "verify2fmodel"
git = "https://github.com/turian/verify2fmodel.git"
rev = "v0.9.10"
```
