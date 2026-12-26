# torch2fmodel 0.9.8 qualification

We tested the wheel and source distribution from [one public build](https://github.com/turian/torch2fmodel/actions/runs/51919378953/attempts/1). The [manifest](qualification.json) identifies the [package source](https://github.com/turian/torch2fmodel/commit/dc05426c0b66759633b018f057d9515a0b4e5025), the [independent verifier](https://github.com/turian/verify2fmodel/commit/09c150afcb68505cbbd8cb1aad3158e7966f6ec2) and both [archive hashes](checksums.sha256). We ran the GPUs on a local build of the same source. The public build gave the same two files, byte for byte.

## What passed on CPU?

We installed the wheel outside the checkout in every environment. It passed all 46 quickstart examples, and we checked the GPU declaration and all 17 installed modules against it. The build jobs did not install the source distribution, so we did that on [a separate Linux worker](https://modal.com/apps/turian/main/ap-PZceyup8QGrqNExIudioZZ) with Python 3.12.12 and Torch 2.13.0. It passed the same 46 examples and installed the same package files as the wheel. Our [seven Linux installations](matrix.json) covered Python 3.11 through 3.15 and Torch 2.13.0, 2.14.1 and 2.15.0. With the metrics extra we ran 571 tests in each. The same 513 passed in all seven. Python 3.11–3.13 passed 520 and skipped 48. Python 3.14 passed 518 and skipped 50. Python 3.15 passed 513 and skipped 55. Each job reported three expected failures.

In the [CPU comparison](evidence.json) both scalar and batch scoring matched all 182 published SASSEC targets to three decimal places. The largest absolute raw and clipped differences from McGill were below 2.14 × 10⁻¹⁴ points. We checked 2,748 retained frames across six traces, five mono cases with a duplicated stereo control and 763 retained frames across five frozen cases. Both sustained and asymmetric samplewise gradients passed.

The [independent replay](independent.json) used a [separate observer](https://github.com/turian/torch2fmodel/commit/9e9c095ec128376321f7df752b5a6d07e679cd75). We checked 64 reads and 63 retained frames on a synthetic stereo pair. We detected an altered scorer and verified agreement after restoring the wheel.

## How closely did the CPU scores match McGill on ODAQ?

We compared [210 trials](odaq.json) across 22 references and 121,191 retained frames. On a 32-vCPU worker we ran all 194 distinct pairs through McGill PQevalAudio Basic v1r0 with GNU Octave 9.4.0. We reused no answers. The comparison took 41 min 54 s, including 6 min 42 s for CPU scoring and 33 min 26 s for McGill. The run saved no answers.

We checked the existing input files against the manifest digest before scoring. The receipt lists the dataset and revision as `unknown` because the worker used those files without downloading the dataset.

Scalar and batch CPU scores agreed exactly. The maximum absolute differences from McGill were approximately 2.8422 × 10⁻¹⁴ for AvgModDiff1B, 4.4409 × 10⁻¹⁶ for ADBB and 2.1316 × 10⁻¹⁴ points for both raw and clipped scores. We used no listener ratings. The results measure agreement with the reference implementation.

## Did the GPUs agree with the CPU?

Yes, in every comparison that we made. 0.9.8 is the first release in which all eight [CUDA runs](cuda.json) pass. In [0.9.7](../0.9.7/README.md) all eight failed the sustained gradient at 41,954 or 46,720 of 131,072 coordinates, and three of five frozen cases.

- **Sustained gradient:** no coordinate is outside the tolerance. The largest difference is 1.73 × 10⁻¹⁷ for the raw score and 1.93 × 10⁻¹⁷ for AvgModDiff1B, which `cuda.json` does not store.
- **Frozen cases:** all five pass, with 763 retained frames in total. In the retained frames each GPU gives every level difference the same sign as the CPU.
- **Scores:** 182 SASSEC pairs and six traces pass. The largest raw-score difference from McGill is about 2.84 × 10⁻¹⁴ points on every GPU.
- **Other gradients:** both asymmetric cases, all three ADBB comparisons and both finite difference steps that preserved branch decisions pass. An ordinary call, with no stage of the scorer replaced, gives the observed score and gradients. A planted cut in the state between tiles changes all three gradients and is detected.

The scorer changed and the tolerance did not. 0.9.8 treats two values that differ by at most 2⁻⁴⁰ of their size as [tied](../../../docs/reference-bugs.md#torch2fmodel-lets-rounding-choose-a-gradient), so rounding no longer chooses their gradient. The devices still round differently. On the sustained signal some almost equal values get another sign than on the CPU, in the same two patterns as before, and these signs no longer reach the gradient.

| Runtime | GPUs | Envelope changes with another sign than on the CPU | Modulation differences with another sign |
| --- | --- | ---: | ---: |
| Torch 2.13.0+cu126 | T4, A10, H200 | 338 | 64 |
| Torch 2.13.0+cu126 | A100-40GB, L40S | 376 | 64 |
| Torch 2.14.1+cu130 | B200 | 338 | 64 |
| Torch 2.14.1+cu130 | RTX PRO 6000, B300 (advisory) | 376 | 64 |

## What does a CUDA pass not show?

- **Other signals.** We compared three gradients, on a sustained and an asymmetric signal. A real difference close to the limit of 2⁻⁴⁰ can fall on either side of it on two devices, and one of them then treats the values as tied. It returns a zero slope for an absolute value and half to each side of a maximum. [The theorem](../../../formal/lean/Model.lean) allows this. We did not measure how close the differences on these signals come to the limit.
- **Other systems.** Each GPU ran once, with one driver and one of two PyTorch versions. The B300 row is advisory.
- **Usefulness.** Agreement between devices does not show that a gradient helps training or follows listeners.

The A10 reported 25,308,430,336 bytes of memory. Every A10 in our earlier records reported 23,707,451,392. ECC memory protection that was off on this host could explain the difference, but the logs do not record it (unconfirmed). The A10's largest sustained raw-gradient difference equals that of the T4, H200 and B200. We changed our reader to accept this size, because the verifier at the qualified commit refuses it. With only that field set to the old size, that verifier accepts this record with zero failures.

All 18 device tests passed: [17 for two GPUs](https://github.com/turian/torch2fmodel/blob/dc05426c0b66759633b018f057d9515a0b4e5025/tests/test_cuda_multigpu.py) and [one for the metric](https://github.com/turian/torch2fmodel/blob/dc05426c0b66759633b018f057d9515a0b4e5025/tests/test_cuda_metric.py). They ran on two L40S GPUs with torchmetrics 1.9.0.

## How can we check the record?

We verify both sets of digests from this directory, then run the independent reader from the repository root. It reports zero failures, and `--require-passing` would reject any.

```sh
sha256sum --strict --check record.sha256
sha256sum --strict --check odaq.sha256
cd ../../..
cargo run --locked --bin release -- --cuda-check results/torch2fmodel/0.9.8/cuda.json --require-structured --require-passing
cargo test --locked --bin release records_describe_the_same_candidate
```

We keep these results separate from [the release decision](https://github.com/turian/torch2fmodel/issues/635).
