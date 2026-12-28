# torch2fmodel 0.9.7 qualification

We tested the wheel and source distribution from [one public build](https://github.com/turian/torch2fmodel/actions/runs/51882931098/attempts/1). The [manifest](qualification.json) identifies the [package source](https://github.com/turian/torch2fmodel/commit/17aa34191aa67fa0516f4dd1eb80c5671df5779a), the [independent verifier](https://github.com/turian/verify2fmodel/commit/8b40b2f47db2df2bf4155c840cee549523fccb1d) and both [archive hashes](checksums.sha256).

## What passed on CPU?

We installed the wheel outside the checkout in every environment. It passed all 46 quickstart examples, and we checked the GPU declaration and all 17 installed modules against it. The build jobs did not install the source distribution, so we did that on [a separate Linux worker](https://modal.com/apps/turian/main/ap-FqX2ePy2AJtE2qyx6B5KxA) with Python 3.12.12 and Torch 2.13.0. It passed the same 46 examples and installed the same package files as the wheel. Our [seven Linux installations](matrix.json) covered Python 3.11 through 3.15 and Torch 2.13.0, 2.14.1 and 2.15.0. With the metrics extra we ran 564 tests in each. The same 506 passed in all seven. Python 3.14 passed 511 and Python 3.11–3.13 passed 513. Each job reported three expected failures.

In the [CPU comparison](evidence.json) both scalar and batch scoring matched all 182 published SASSEC targets to three decimal places. The largest absolute raw and clipped differences from McGill were below 2.14 × 10⁻¹⁴ points. We checked 2,748 retained frames across six traces, five mono cases with a duplicated stereo control and 763 retained frames across five frozen cases. Both sustained and asymmetric samplewise gradients passed.

The [independent replay](independent.json) used a [separate observer](https://github.com/turian/torch2fmodel/commit/9e9c095ec128376321f7df752b5a6d07e679cd75). We checked 64 reads and 63 retained frames on a synthetic stereo pair. We detected an altered scorer and verified agreement after restoring the wheel.

## How closely did the CPU scores match McGill on ODAQ?

We compared [210 trials](odaq.json) across 22 references and 121,191 retained frames. On a 32-vCPU worker we ran all 194 distinct pairs through McGill PQevalAudio Basic v1r0 with GNU Octave 9.4.0. We reused no answers. The comparison took 41 min 31 s, including 6 min 30 s for CPU scoring and 33 min 16 s for McGill.

We checked the existing input files against the manifest digest before scoring. The receipt lists the dataset and revision as `unknown` because the worker used those files without downloading the dataset. We recomputed every McGill answer.

Scalar and batch CPU scores agreed exactly. The maximum absolute differences from McGill were approximately 2.8422 × 10⁻¹⁴ for AvgModDiff1B, 4.4409 × 10⁻¹⁶ for ADBB and 2.1316 × 10⁻¹⁴ points for both raw and clipped scores. We used no listener ratings. The results measure agreement with the reference implementation.

## Where did CUDA disagree?

All eight [CUDA runs](cuda.json) failed the sustained samplewise gradient comparison and three frozen cases. In cases A, B and C the first difference was the signed decibel decision at frame 85, band 101. The CUDA batch returned 1 and the CPU scalar returned 0. Cases D and E passed with 173 and 71 retained frames.

| Runtime | GPUs | Raw gradient coordinates outside tolerance out of 131,072 |
| --- | --- | ---: |
| Torch 2.13.0+cu126 | T4, A10, L40S, H200 | 41,954 |
| Torch 2.13.0+cu126 | A100-40GB | 46,720 |
| Torch 2.14.1+cu130 | B300 (advisory) | 41,954 |
| Torch 2.14.1+cu130 | B200, RTX PRO 6000 | 46,720 |

These are the same two failure patterns as in 0.9.6, with the same coordinates and maxima. The L40S and B200 each gave the other pattern this time, so a GPU model does not fix the pattern. We have not traced the cause. We refused the first A100 attempt before scoring because the worker supplied an 80 GB card, and repeated it on the 40 GB card. The raw-score gradient differences stay below 2.7 × 10⁻⁶. The AvgModDiff1B gradient, which `cuda.json` does not store, differs by up to 2.93 × 10⁻⁶.

Each GPU passed the 182 SASSEC pairs, six traces, both asymmetric cases and all three ADBB gradient comparisons. Both finite difference steps that preserved branch decisions passed. These directional checks cannot establish samplewise agreement. For the first time we also compared an ordinary call, with no stage of the scorer replaced, with the observed one. The score and the gradients of the score and both features agreed on every GPU. A planted cut in the state between tiles changed all three gradients and was detected.

All 18 device tests passed: [17 for two GPUs](https://github.com/turian/torch2fmodel/blob/17aa34191aa67fa0516f4dd1eb80c5671df5779a/tests/test_cuda_multigpu.py) and [one for the metric](https://github.com/turian/torch2fmodel/blob/17aa34191aa67fa0516f4dd1eb80c5671df5779a/tests/test_cuda_metric.py). They ran on two L40S GPUs with torchmetrics 1.9.0.

## How can we check the record?

We verify both sets of digests from this directory, then run the independent reader from the repository root. The structured check reports eight failures. Adding `--require-passing` rejects the same evidence.

```sh
sha256sum --strict --check record.sha256
sha256sum --strict --check odaq.sha256
cd ../../..
cargo run --locked --bin release -- --cuda-check results/torch2fmodel/0.9.7/cuda.json --require-structured
cargo test --locked --bin release records_describe_the_same_candidate
```

We keep these device results separate from [the release decision](https://github.com/turian/torch2fmodel/issues/635).
