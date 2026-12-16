# verify2fmodel 0.9.1

We are preparing this source release alongside [torch2fmodel 0.9.1](https://github.com/turian/torch2fmodel/issues/277). Qualification of the paired archives is pending.

## Use the verifier

We keep the v1 JSONL format and expand the [fixture set](https://github.com/turian/verify2fmodel/blob/v0.9.1/verification/fixtures.json) to eight calibration, two window and fifteen historical boundary cases. We submit all rows for each requested stage. For older submissions we use the [original checker and recipes](https://github.com/turian/verify2fmodel/blob/v0.9.0/docs/release-0.9.0.md#use-the-verifier) with two, two and five cases respectively.

With Rust 1.100.1 we save the [window example](https://github.com/turian/verify2fmodel/blob/v0.9.1/docs/omnibus.md#try-a-window-submission) as `results.jsonl` and run the following commands after tagging.

```sh
cargo install --git https://github.com/turian/verify2fmodel.git --tag v0.9.1 --locked --bin portable-check verify2fmodel
portable-check --results results.jsonl
```

With Lean 4.36.0 we add this dependency to `lakefile.toml`, run `lake --keep-toolchain update` and use `import Model` to [check the threshold](https://github.com/turian/verify2fmodel/blob/v0.9.1/docs/omnibus.md#check-the-threshold-in-lean).

```toml
[[require]]
name = "verify2fmodel"
git = "https://github.com/turian/verify2fmodel.git"
rev = "v0.9.1"
```
