# verify2fmodel 0.9.7

We use this release with [torch2fmodel 0.9.7](https://github.com/turian/torch2fmodel/releases/tag/v0.9.7). torch2fmodel keeps the public names and defaults of 0.9.6 and refuses [some calls that 0.9.6 accepted](https://github.com/turian/torch2fmodel/blob/17aa34191aa67fa0516f4dd1eb80c5671df5779a/PACKAGE.md). The [qualification record](../results/torch2fmodel/0.9.7/README.md) separates installed CPU results from the CUDA comparisons.

## Use the verifier

We keep the v1 JSONL format and the expanded [fixture set](../verification/fixtures.json) of eight calibration, six window and fifteen historical boundary cases. Four window cases are new, so a complete window submission for 0.9.6 needs four more rows. We submit all rows for each requested stage. For older submissions we use the [0.9.6 checker and recipes](https://github.com/turian/verify2fmodel/blob/v0.9.6/docs/release-0.9.6.md#use-the-verifier) with two window cases, or the [original ones](https://github.com/turian/verify2fmodel/blob/v0.9.0/docs/release-0.9.0.md#use-the-verifier) with two, two and five cases respectively.

With Rust 1.100.1 we save the [window example](omnibus.md#try-a-window-submission) as `results.jsonl` and run the following commands.

```sh
cargo install --git https://github.com/turian/verify2fmodel.git --tag v0.9.7 --locked --bin portable-check verify2fmodel
portable-check --results results.jsonl
```

With Lean 4.36.0 we add this dependency to `lakefile.toml`, run `lake --keep-toolchain update` and use `import Model` to [check the threshold](omnibus.md#check-the-threshold-in-lean).

```toml
[[require]]
name = "verify2fmodel"
git = "https://github.com/turian/verify2fmodel.git"
rev = "v0.9.7"
```
