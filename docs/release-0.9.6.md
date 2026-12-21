# verify2fmodel 0.9.6

We use this release with [torch2fmodel 0.9.6](https://github.com/turian/torch2fmodel/releases/tag/v0.9.6). We keep the public scoring API of 0.9.5. The [qualification record](../results/torch2fmodel/0.9.6/README.md) separates installed CPU results from the CUDA comparisons.

## Use the verifier

We keep the v1 JSONL format and the expanded [fixture set](https://github.com/turian/verify2fmodel/blob/v0.9.6/verification/fixtures.json) of eight calibration, two window and fifteen historical boundary cases. We submit all rows for each requested stage. For older submissions we use the [original checker and recipes](https://github.com/turian/verify2fmodel/blob/v0.9.0/docs/release-0.9.0.md#use-the-verifier) with two, two and five cases respectively.

With Rust 1.100.1 we save the [window example](https://github.com/turian/verify2fmodel/blob/v0.9.6/docs/omnibus.md#try-a-window-submission) as `results.jsonl` and run the following commands.

```sh
cargo install --git https://github.com/turian/verify2fmodel.git --tag v0.9.6 --locked --bin portable-check verify2fmodel
portable-check --results results.jsonl
```

With Lean 4.36.0 we add this dependency to `lakefile.toml`, run `lake --keep-toolchain update` and use `import Model` to [check the threshold](https://github.com/turian/verify2fmodel/blob/v0.9.6/docs/omnibus.md#check-the-threshold-in-lean).

```toml
[[require]]
name = "verify2fmodel"
git = "https://github.com/turian/verify2fmodel.git"
rev = "v0.9.6"
```
