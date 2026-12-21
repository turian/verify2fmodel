# torch2fmodel 0.9.6 qualification

We tested the wheel and source distribution from [one public build](https://github.com/turian/torch2fmodel/actions/runs/50732301563/attempts/1). The [manifest](qualification.json) identifies the [package source](https://github.com/turian/torch2fmodel/commit/4dd804dd2b6ff36ed18f032e4fe5b8afd9873e18), the [independent verifier](https://github.com/turian/verify2fmodel/commit/b94d743c3895a2790ea007cdc9e10a8bfbc13f9b) and both [archive hashes](checksums.sha256).

## What passed on CPU?

We installed both archives outside the checkout. Each passed all 41 quickstart examples. We checked the GPU declaration and all 15 installed modules against the wheel. Our [seven Linux installations](matrix.json) covered Python 3.11 through 3.15 and Torch 2.13.0, 2.14.1 and 2.15.0. With the metrics extra, 335 tests passed across all seven. One additional test passed on Python 3.11–3.14. Each job reported three expected failures.

In the [CPU comparison](evidence.json) both scalar and batch scoring matched all 182 published SASSEC targets to three decimal places. The largest absolute raw and clipped differences from McGill were below 2.85 × 10⁻¹⁴ points. We checked 2,748 retained frames across six traces, five mono cases with a duplicated stereo control and 763 retained frames across five frozen cases. Both sustained and asymmetric samplewise gradients passed.

The [independent replay](independent.json) used a [separate observer](https://github.com/turian/torch2fmodel/commit/1be924f9123d69a8c0b8a310e7c750f53eb7ef38). We checked 64 reads and 63 retained frames on a synthetic stereo pair. We detected an altered scorer and verified agreement after restoring the wheel.

## How closely did the CPU scores match McGill on ODAQ?

We compared [210 trials](odaq.json) across 22 references and 121,191 retained frames. On a 32-vCPU worker we ran all 194 distinct pairs through McGill PQevalAudio Basic v1r0 with GNU Octave 9.4.0. We reused no answers. The comparison took 43 min 34 s, including 6 min 16 s for CPU scoring and 36 min 2 s for McGill.

We checked the existing input files against the manifest digest before scoring. The receipt lists the dataset and revision as `unknown` because the worker used those files without downloading the dataset. We recomputed every McGill answer.

Scalar and batch CPU scores agreed exactly. The maximum absolute differences from McGill were approximately 2.8422 × 10⁻¹⁴ for AvgModDiff1B, 4.4409 × 10⁻¹⁶ for ADBB and 2.1316 × 10⁻¹⁴ points for both raw and clipped scores. We used no listener ratings. The results measure agreement with the reference implementation.

## Where did CUDA disagree?

All eight [CUDA runs](cuda.json) failed the sustained samplewise gradient comparison and three frozen cases. In cases A, B and C the first difference was the signed decibel decision at frame 85, band 101. The CUDA batch returned 1 and the CPU scalar returned 0. Cases D and E passed with 173 and 71 retained frames.

| Runtime | GPUs | Raw gradient coordinates outside tolerance out of 131,072 |
| --- | --- | ---: |
| Torch 2.13.0+cu126 | T4, A10, H200 | 41,954 |
| Torch 2.13.0+cu126 | A100-40GB, L40S | 46,720 |
| Torch 2.14.1+cu130 | B200, B300 (advisory) | 41,954 |
| Torch 2.14.1+cu130 | RTX PRO 6000 | 46,720 |

Each GPU passed the 182 SASSEC pairs, six traces, both asymmetric cases and all three ADBB gradient comparisons. Both finite difference steps that preserved branch decisions passed. These directional checks cannot establish samplewise agreement. All [16 device tests](https://github.com/turian/torch2fmodel/blob/4dd804dd2b6ff36ed18f032e4fe5b8afd9873e18/tests/test_cuda_multigpu.py) passed on two L40S GPUs with torchmetrics 1.9.0.

## How can we check the record?

We verify both sets of digests from this directory, then run the independent reader from the repository root. The structured check reports eight failures. Adding `--require-passing` rejects the same evidence.

```sh
sha256sum --strict --check record.sha256
sha256sum --strict --check odaq.sha256
cd ../../..
cargo run --locked --bin release -- --cuda-check results/torch2fmodel/0.9.6/cuda.json --require-structured
cargo test --locked --bin release records_describe_the_same_candidate
```

We keep [the device results](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7902649036) separate from [the release decision](https://github.com/turian/torch2fmodel/issues/526).
