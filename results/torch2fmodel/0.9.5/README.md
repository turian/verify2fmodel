# torch2fmodel 0.9.5 qualification

We tested the [0.9.5 wheel](https://pypi.org/project/torch2fmodel/0.9.5/#files) and source distribution from [one public build](https://github.com/turian/torch2fmodel/actions/runs/50575830864/attempts/1). The [manifest](qualification.json) identifies the [package source](https://github.com/turian/torch2fmodel/commit/2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1), the [independent verifier](https://github.com/turian/verify2fmodel/commit/d88ce5b60887bd612db66b2e46b6a0ee1f0255a8) and both [archive hashes](checksums.sha256). We used the same wheel throughout.

## What passed on CPU?

We installed the source distribution outside the checkout and repeated the check with the wheel. Both passed 35 quickstart examples. We matched all 15 installed modules to the wheel. In the [six Linux environments](matrix.json) we tested Python 3.11 through 3.15 with Torch 2.13.0+cpu and Python 3.13.18 with Torch 2.15.0+cpu. With the metrics extra, 317 tests passed in all six environments. Four more passed on Python 3.11–3.14. The other tests were skipped or were expected failures.

In the [reference CPU run](evidence.json), scalar and batch scoring matched all 182 published SASSEC targets to three decimal places. Raw and clipped scores differed from McGill by at most 2.14 × 10⁻¹⁴ points. We compared 2,748 retained frames across six traces and another 763 across five frozen cases. The sustained and asymmetric samplewise gradients passed.

The [independent replay](independent.json) used a [separate observer](https://github.com/turian/torch2fmodel/commit/1be924f9123d69a8c0b8a310e7c750f53eb7ef38). On a synthetic stereo pair we checked 64 reads and 63 retained frames. Changing the installed score broke agreement. Restoring the wheel restored agreement.

## How closely did the CPU scores match McGill on ODAQ?

We compared [210 trials](odaq.json) across 22 references and 121,191 retained frames. On a 32-vCPU Debian 13 worker we ran all 194 distinct pairs through McGill PQevalAudio Basic v1r0 with GNU Octave 9.4.0. We reused no answers. The comparison took 40 min 21 s, including 6 min 22 s for CPU scoring and 32 min 44 s for McGill.

We reused the [verified input stage](https://github.com/turian/verify2fmodel/blob/d88ce5b60887bd612db66b2e46b6a0ee1f0255a8/adapters/odaq/odaq_release.rs#L1059-L1075). The receipt identifies those inputs by the manifest digest and leaves the dataset and revision fields as `unknown` because this run fetched no dataset. The [driver](https://github.com/turian/torch2fmodel/blob/f22e46423100923636dc121b35275674caaffcab/experiments/verification/odaq.py#L134-L138) reads the FFmpeg version from that manifest and the Octave version from the running worker. FFmpeg 6.1.1 identifies the earlier decoding step.

Scalar and batch CPU scores agreed exactly. The largest absolute differences from McGill were below 2.85 × 10⁻¹⁴ for AvgModDiff1B, 4.45 × 10⁻¹⁶ for ADBB and 2.14 × 10⁻¹⁴ points for raw and clipped scores. We used no listener ratings. This comparison measures agreement with the reference implementation.

## Where did CUDA disagree?

All eight [CUDA runs](cuda.json) failed the sustained samplewise gradient comparison and three frozen cases. In cases A, B and C the first difference was the signed decibel decision at frame 85, band 101. The CUDA batch returned 1 and the CPU scalar returned 0. Cases D and E passed with 173 and 71 retained frames.

| Runtime | GPUs | Raw gradient coordinates outside tolerance out of 131,072 |
| --- | --- | ---: |
| Torch 2.13.0+cu126 | T4, H200 | 41,954 |
| Torch 2.13.0+cu126 | A10, A100-40GB, L40S | 46,720 |
| Torch 2.14.1+cu130 | B200, RTX PRO 6000, B300 (advisory) | 41,954 |

On each GPU, both asymmetric cases and all three ADBB gradient comparisons passed. Both finite difference steps that preserved the branch decisions passed. These directional checks do not establish samplewise agreement. Each GPU passed six traces and all 182 SASSEC pairs. We ran [16 separate device tests](https://github.com/turian/torch2fmodel/blob/2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1/tests/test_cuda_multigpu.py) on two L4s with torchmetrics 1.9.0. All passed.

## Check the record

From this directory we verify the [record digests](record.sha256) and the [ODAQ digest](odaq.sha256). From the repository root we check the structured CUDA evidence and run the tests that bind all records to the same candidate.

```sh
sha256sum --strict --check record.sha256
sha256sum --strict --check odaq.sha256
cd ../../..
cargo run --locked --bin release -- --cuda-check results/torch2fmodel/0.9.5/cuda.json --require-structured
cargo test --locked --bin release records_describe_the_same_candidate
```

We record the [measured results](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7880045496) separately from the [release decision](https://github.com/turian/torch2fmodel/issues/505). The GPU findings limit the numerical claims we can make about this wheel.
