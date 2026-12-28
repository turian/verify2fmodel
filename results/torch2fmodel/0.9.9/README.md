# torch2fmodel 0.9.9 qualification

We tested the wheel and source distribution from [one public build](https://github.com/turian/torch2fmodel/actions/runs/52233525872/attempts/1). The [manifest](qualification.json) identifies the [package source](https://github.com/turian/torch2fmodel/commit/91719f1d1f8b4ffe0357429355214853912074ca), the [independent verifier](https://github.com/turian/verify2fmodel/commit/196451b85876a20dd7de87c756933cdd3676f7cf) and both [archive hashes](checksums.sha256). Every check below used these files unless we say otherwise.

## What passed on CPU?

We installed the wheel outside the checkout in every environment. It passed all 49 quickstart examples, and we checked the GPU declaration and all 17 installed modules against it. The build jobs did not install the source distribution, so we did that on [a separate Linux worker](https://modal.com/apps/turian/main/ap-SbRod2pAr41IieGrx8KbDW) with Python 3.12.12 and Torch 2.13.0. It passed the same 49 examples and installed the same package files as the wheel. Our [seven Linux installations](matrix.json) covered Python 3.11 through 3.15 and Torch 2.13.0, 2.14.1 and 2.15.0. With the metrics extra we ran 645 tests in each. The same 573 passed in all seven. Python 3.11–3.13 passed 585 and skipped 57. Python 3.14 passed 583 and skipped 59. Python 3.15 passed 573 and skipped 69. Each job reported three expected failures.

In the [CPU comparison](evidence.json) both scalar and batch scoring matched all 182 published SASSEC targets to three decimal places. The largest absolute raw and clipped differences from McGill were below 2.14 × 10⁻¹⁴ points. We checked 2,748 retained frames across six traces, five mono cases with a duplicated stereo control and 763 retained frames across five frozen cases. Both sustained and asymmetric samplewise gradients passed.

The [independent replay](independent.json) used a [separate observer](https://github.com/turian/torch2fmodel/commit/904aae7d8a3f5460416ad3545c662005d7a37809). We checked 64 reads and 63 retained frames on a synthetic stereo pair. We detected an altered scorer and verified agreement after restoring the wheel. On the same wheel we also required the right scores and metric copies inside `torch.func.functionalize`, which the published 0.9.8 wheel does not give.

Before the final build our [weekly checks](https://github.com/turian/torch2fmodel/actions/runs/52232827437) passed on the source at the same commit. They compared 416 generated pairs with McGill's program, and the largest raw-score difference was about 4.4 × 10⁻¹³ points. That run did not use these two files.

## How closely did the CPU scores match McGill on ODAQ?

We compared [210 trials](odaq.json) across 22 references and 121,191 retained frames. On a 32-vCPU worker we ran all 194 distinct pairs through McGill PQevalAudio Basic v1r0 with GNU Octave 9.4.0. We reused no answers. The comparison took 43 min 9 s, including 6 min 50 s for CPU scoring and 34 min 30 s for McGill. The run saved no answers.

We checked the existing input files against the manifest digest before scoring. The receipt lists the dataset and revision as `unknown` because the worker used those files without downloading the dataset.

Scalar and batch CPU scores agreed exactly. The maximum absolute differences from McGill were approximately 2.8422 × 10⁻¹⁴ for AvgModDiff1B, 4.4409 × 10⁻¹⁶ for ADBB and 2.1316 × 10⁻¹⁴ points for both raw and clipped scores. [The installed wheel ran in a sandbox](https://github.com/turian/verify2fmodel/pull/560) that cannot reach the network, the listener ratings or any saved McGill answers. We used no listener ratings. The results measure agreement with the reference implementation.

## Did the GPUs agree with the CPU?

Yes, in every comparison that we made. All eight [CUDA runs](cuda.json) pass, as in [0.9.8](../0.9.8/README.md).

- **Sustained gradient:** no coordinate is outside the tolerance. The largest difference is 1.73 × 10⁻¹⁷ for the raw score and 1.93 × 10⁻¹⁷ for AvgModDiff1B, which `cuda.json` does not store.
- **Frozen cases:** all five pass, with 763 retained frames in total. In the retained frames each GPU gives every level difference the same sign as the CPU.
- **Scores:** 182 SASSEC pairs and six traces pass. The largest raw-score difference from McGill is about 2.84 × 10⁻¹⁴ points on every GPU.
- **Other gradients:** both asymmetric cases, all three ADBB comparisons and both finite difference steps that preserved branch decisions pass. An ordinary call, with no stage of the scorer replaced, gives the observed score and gradients. A planted cut in the state between tiles changes all three gradients and is detected.

The devices still round differently. On the sustained signal some almost equal values get another sign than on the CPU, in the same two patterns as in 0.9.8. The scorer [treats such values as tied](../../../docs/reference-bugs.md#torch2fmodel-lets-rounding-choose-a-gradient), so these signs do not reach the gradient.

| Runtime | GPUs | Envelope changes with another sign than on the CPU | Modulation differences with another sign |
| --- | --- | ---: | ---: |
| Torch 2.13.0+cu126 | T4, L40S, H200 | 338 | 64 |
| Torch 2.13.0+cu126 | A10, A100-40GB | 376 | 64 |
| Torch 2.14.1+cu130 | B200, B300 (advisory) | 338 | 64 |
| Torch 2.14.1+cu130 | RTX PRO 6000 | 376 | 64 |

**The B300 needed six runs.** The first four received a card named "NVIDIA B300 SXM6 PC". Our probe lists only "NVIDIA B300 SXM6 AC", so it stopped at the name, before any comparison. For the fifth we let the probe [accept both names](https://github.com/turian/torch2fmodel/commit/fee843bc029fb8dad588944350f3bcb38867e33f). It received the listed card and passed, but we do not count it, because that probe is not the one in the release commit. The sixth used the release commit's probe, received the listed card and passed with the same results. We ran no test on the other card.

The A10 row came from an A10G, as in 0.9.5. The three archives in between used an A10.

All 18 device tests passed: [17 for two GPUs](https://github.com/turian/torch2fmodel/blob/91719f1d1f8b4ffe0357429355214853912074ca/tests/test_cuda_multigpu.py) and [one for the metric](https://github.com/turian/torch2fmodel/blob/91719f1d1f8b4ffe0357429355214853912074ca/tests/test_cuda_metric.py). They ran on two L40S GPUs with torchmetrics 1.9.0.

## What does a CUDA pass not show?

- **Other signals.** We compared three gradients, on a sustained and an asymmetric signal. A real difference close to the limit of 2⁻⁴⁰ can fall on either side of it on two devices, and one of them then treats the values as tied. It returns a zero slope for an absolute value and half to each side of a maximum. [The theorem](../../../formal/lean/Model.lean) allows this. We did not measure how close the differences on these signals come to the limit.
- **Other systems.** Each row comes from one complete run, with one driver and one of two PyTorch versions. The B300 row is advisory.
- **Usefulness.** Agreement between devices does not show that a gradient helps training or follows listeners.

## How can we check the record?

We verify both sets of digests from this directory, then run the independent reader from the repository root. It reports zero failures, and `--require-passing` would reject any.

```sh
sha256sum --strict --check record.sha256
sha256sum --strict --check odaq.sha256
cd ../../..
cargo run --locked --bin release -- --cuda-check results/torch2fmodel/0.9.9/cuda.json --require-structured --require-passing
cargo test --locked --bin release records_describe_the_same_candidate
```

We keep these results separate from [the release decision](https://github.com/turian/torch2fmodel/issues/737).
