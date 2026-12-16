# verify2fmodel 0.9.1

We expanded the fixtures for testing independent implementations and checked the [torch2fmodel 0.9.1 wheel](https://pypi.org/project/torch2fmodel/0.9.1/#files) against McGill PQevalAudio Basic v1r0. We include the [qualification record and archive hashes](https://github.com/turian/verify2fmodel/tree/v0.9.1/results/torch2fmodel/0.9.1) in this source release.

## What we found

- Across [210 ODAQ trials](https://github.com/turian/torch2fmodel/actions/runs/49720767660/job/153166413222), the largest absolute difference in raw or clipped CPU scores was below 2.85 × 10⁻¹⁴ points. We compared implementations without using listener ratings.
- CPU and two A100 configurations reproduced all 182 published SASSEC scores to three decimal places. [Strict CUDA agreement failed](https://github.com/turian/torch2fmodel/issues/277#issuecomment-7760967284) on three synthetic cases. Scalar and batch gradients differed on a sustained stereo signal on both CPU and GPU.
- The [Lean proof](https://github.com/turian/verify2fmodel/blob/v0.9.1/formal/aeneas/GateRefinement.lean) covers the five-sample activity test extracted from Rust. We tested the installed PyTorch scorer separately.

The [qualification run](https://github.com/turian/torch2fmodel/actions/runs/49720767660/attempts/1) used [this verifier revision](https://github.com/turian/verify2fmodel/tree/a2efe7f6944db7355dfbcae6abcd4850d427b6fb) and [this Python observer](https://github.com/turian/torch2fmodel/tree/b521e8218ca5c45c7656f5a2fdabf150ac8d0c9b/experiments/verification).

## Use the verifier

We keep the v1 JSONL format and expand the [fixture set](https://github.com/turian/verify2fmodel/blob/v0.9.1/verification/fixtures.json) to eight calibration, two window and fifteen historical boundary cases. We submit all rows for each requested stage. For older submissions we use the [original checker and recipes](https://github.com/turian/verify2fmodel/blob/v0.9.0/docs/release-0.9.0.md#use-the-verifier) with two, two and five cases respectively.

With Rust 1.100.1 we save the [window example](https://github.com/turian/verify2fmodel/blob/v0.9.1/docs/omnibus.md#try-a-window-submission) as `results.jsonl` and run the following commands.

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
