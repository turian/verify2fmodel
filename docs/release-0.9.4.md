# verify2fmodel 0.9.4

We checked the [torch2fmodel 0.9.4 wheel](https://pypi.org/project/torch2fmodel/0.9.4/#files) and source distribution against McGill PQevalAudio Basic v1r0, added permanent Rust and Lean claims for constant tables, multi-GPU receipts, PCM16 saturation, and the ITU-R BS.1387 Table 6 `fc[100]` conformance audit, wired pinned `detection-autograd` and `metric-state` replays into CI, and pinned release candidate verification to torch2fmodel 0.9.4. We include the [qualification record and archive hashes](https://github.com/turian/verify2fmodel/tree/v0.9.4/results/torch2fmodel/0.9.4) in this source release.

## What we found

- Across [210 ODAQ v1 and BSU trials](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/odaq.json) (194 fresh McGill pairs under GNU Octave 8.4.0, 22 references and 121,191 retained frames, completed off-GitHub on a 32-vCPU Ubuntu 24.04 Modal worker in 1,790.95 s), the largest absolute difference from McGill in raw or clipped CPU scores was below 2.14 × 10⁻¹⁴ points and scalar and batch CPU modes agreed within 7.11 × 10⁻¹⁵ points. We compared implementations without using listener ratings.
- Reference CPU scoring matched all 182 published SASSEC scores to three decimal places (max abs below 2.14 × 10⁻¹⁴ against McGill) and passed all sustained and asymmetric CPU gradient checks with zero failed coordinates. Across an [eight-GPU Modal sweep](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/cuda.json) (`T4`, `A10`, `A100-40GB`, `L40S`, `H200`, `B200`, `RTX-PRO-6000` and advisory `B300`), all eight GPUs matched all 182 SASSEC scores and passed six native traces and asymmetric gradient checks, while strict CUDA branch agreement failed at frame 85 `signed_dB` (band 101) on cases A, B and C and sustained samplewise CUDA gradients differed at 41,954 or 46,720 of 131,072 coordinates. A separate `L4:2` multi-GPU smoke check passed at 0.0 difference between `cuda:0` and non-current `cuda:1` (including gradients, `TwoFModel` and warm CUDA graph capture of cached constant tables).
- Six Linux x86-64 environments in the [compatibility matrix](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/matrix.json) each passed 37 quickstart examples, verified 15 installed module origins and ran the 282-test suite with both base Torch-only torch2fmodel and `torch2fmodel[metrics]` (238 passed on Python 3.11–3.14; 234 on Python 3.15.0).
- The [Lean proof](https://github.com/turian/verify2fmodel/blob/v0.9.4/formal/aeneas/GateRefinement.lean) covers the five-sample activity test extracted from Rust. We tested the installed PyTorch scorer separately.

The [qualification run](https://github.com/turian/torch2fmodel/actions/runs/50313467236/attempts/1) and standalone [ODAQ receipt](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/odaq.json) used [this verifier revision](https://github.com/turian/verify2fmodel/tree/7203f19ed245f73e13342d222744a7abdb26c145) and [this Python observer](https://github.com/turian/torch2fmodel/tree/9d1aa538863a90aaac8ad196da80fe7e1642a872/experiments/verification) on [torch2fmodel commit `4d454a62`](https://github.com/turian/torch2fmodel/tree/4d454a62b067c794394d7c64a21aed7b0e818cf7).

## Use the verifier

We keep the v1 JSONL format and the expanded [fixture set](https://github.com/turian/verify2fmodel/blob/v0.9.4/verification/fixtures.json) of eight calibration, two window and fifteen historical boundary cases. We submit all rows for each requested stage. For older submissions we use the [original checker and recipes](https://github.com/turian/verify2fmodel/blob/v0.9.0/docs/release-0.9.0.md#use-the-verifier) with two, two and five cases respectively.

With Rust 1.100.1 we save the [window example](https://github.com/turian/verify2fmodel/blob/v0.9.4/docs/omnibus.md#try-a-window-submission) as `results.jsonl` and run the following commands.

```sh
cargo install --git https://github.com/turian/verify2fmodel.git --tag v0.9.4 --locked --bin portable-check verify2fmodel
portable-check --results results.jsonl
```

With Lean 4.36.0 we add this dependency to `lakefile.toml`, run `lake --keep-toolchain update` and use `import Model` to [check the threshold](https://github.com/turian/verify2fmodel/blob/v0.9.4/docs/omnibus.md#check-the-threshold-in-lean).

```toml
[[require]]
name = "verify2fmodel"
git = "https://github.com/turian/verify2fmodel.git"
rev = "v0.9.4"
```
