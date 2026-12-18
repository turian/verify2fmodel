# torch2fmodel 0.9.4 qualification

We compared the installed [torch2fmodel 0.9.4](https://pypi.org/project/torch2fmodel/0.9.4/#files) wheel with McGill PQevalAudio Basic v1r0 on Linux x86-64. The [archive hashes](checksums.sha256) identify the exact wheel and source distribution. The [qualification run](https://github.com/turian/torch2fmodel/actions/runs/50313467236/attempts/1) used [this product revision](https://github.com/turian/torch2fmodel/tree/4d454a62b067c794394d7c64a21aed7b0e818cf7).

## What did we compare?

- In the [reference CPU environment](evidence.json) we used Python 3.12.12, Torch 2.13.0+cpu and one Torch thread. Scalar and batch calls each matched all 182 published SASSEC scores to three decimal places and differed from the original raw and clipped scores by at most 2.14 × 10⁻¹⁴. We checked 2,748 retained frames in six of these pairs, five mono cases with a duplicated stereo control, five frozen-challenge cases (763 retained frames) and full sustained and asymmetric CPU gradients (all passing with zero failed coordinates and zero branch changes).
- In the [independent replay](independent.json) we retained 63 of 64 frames on a synthetic stereo pair. We observed a score of 57.23275430556345. The checker rejected reordered or missing rows, a changed wheel hash and a wrong installed score. Restoring the installation restored agreement.
- In the [compatibility matrix](matrix.json) six installations (Python 3.11.14, 3.12.12, 3.13.9, 3.14.0 and 3.15.0 on Torch 2.13.0+cpu, and Python 3.13.18 on Torch 2.15.0+cpu) each passed 37 quickstart examples outside the checkout, checked the origins of 15 installed modules and rejected a checkout substitution. Each environment ran the 282-test suite both with base Torch-only torch2fmodel and with `torch2fmodel[metrics]`; with `[metrics]` installed, Python 3.11–3.14 passed 238 tests (41 skipped, 3 expected failures) and Python 3.15.0 passed 234 tests (45 skipped including known Python 3.15.0 `torch.compile`, worker-thread and checkpoint debug skips, 3 expected failures).

## Full ODAQ comparison

On [210 ODAQ v1 and BSU trials](odaq.json) we compared 194 distinct decoded pairs and 22 references across 121,191 retained frames using our standalone off-GitHub `make odaq-release` runner on a 32-vCPU Ubuntu 24.04 Modal worker (`workers: 32`, total wall time 1,790.95 s) staged from the pinned Hugging Face mirror `turian/ODAQ-Collection` at commit `64f2f2e7f8bc43a788d534a6c95a1372eacccf3b`. All 194 McGill pairs ran fresh under GNU Octave 8.4.0 (`mcgill.provenance: "fresh"`, zero reused pairs). The maximum absolute errors against McGill were at most 2.85 × 10⁻¹⁴ for AvgModDiff1B, 4.45 × 10⁻¹⁶ for ADBB and 2.14 × 10⁻¹⁴ for raw and clipped scores, and CPU scalar and batch modes agreed within 7.11 × 10⁻¹⁵ on scores and 0.0 on ADBB. We used no listener ratings.

The standalone schema-2 receipt (`odaq.json` and [its sidecar digest](odaq.sha256)) binds the observed verifier commit, observer commit, historical product checkout (`491f4d35d0210c5cdd0daead2003980547bd8a46`), candidate archives and full per-condition error maxima. We verified it offline with `replay_odaq --verify-receipt odaq.json --receipt-sha256 odaq.sha256`.

## Limits on agreement

We evaluated the qualified wheel across an [eight-GPU Modal sweep](cuda.json) spanning `T4`, `A10`, `A100-40GB`, `L40S` and `H200` on `torch 2.13.0+cu126` and `B200`, `RTX-PRO-6000` and advisory `B300` on `torch 2.14.1+cu130`, using the unmodified [Modal wheel harness](https://github.com/turian/torch2fmodel/blob/4d454a62b067c794394d7c64a21aed7b0e818cf7/experiments/cuda/modal_wheel.py). All eight GPUs reproduced all 182 published SASSEC scores (raw and clipped max abs 2.85 × 10⁻¹⁴ against McGill), passed all six native traces (2,748 retained rows) and 11 batch/chunk schedules, and passed both asymmetric gradient trials with zero failed coordinates.

On the tie-sensitive sustained fixture, samplewise CUDA gradients differed from scalar gradients at 41,954 of 131,072 coordinates (max abs 2.22 × 10⁻⁶) on `T4`, `A100-40GB`, `L40S`, `H200`, `B200` and `B300`, and at 46,720 coordinates (max abs 2.63 × 10⁻⁶) on `A10` and `RTX-PRO-6000`; `ADBB` gradients had zero failures and bilateral finite differences passed on all eight GPUs. On the frozen challenge, cases D and E passed completely on every GPU, while cases A, B and C failed the strict sign comparison at frame 85 `signed_dB` (band 101, `1 != 0`, channels A: 0, B: 1, C: 0) identically across all eight architectures. Strict CPU and CUDA branch agreement remains open.

We also ran a two-GPU `L4:2` multi-GPU smoke check (`torch 2.14.1+cu130`, recorded under `multi_gpu_smoke` in [cuda.json](cuda.json)) on the exact qualified wheel. With the active CUDA device pinned to `cuda:0`, scoring, feature extraction, gradients, `TwoFModel` and `score_from_features` on non-current `cuda:1` matched `cuda:0` to 0.0 absolute difference, warm CUDA graph capture of cached constant tables succeeded on `cuda:1`, and cross-device `score_from_features` raised the device-mismatch error before finiteness checking.

## Check the record

We ran the [independent verifier revision](https://github.com/turian/verify2fmodel/tree/7203f19ed245f73e13342d222744a7abdb26c145) with a separately pinned [Python observer](https://github.com/turian/torch2fmodel/tree/9d1aa538863a90aaac8ad196da80fe7e1642a872/experiments/verification). The later verifier tag includes these results. The [manifest](qualification.json) binds the product commit, run, verifier, archives and CPU evidence. We preserve the independent replay receipt, the standalone ODAQ receipt and its sidecar digest byte-for-byte including their final newlines.

In this directory, check the saved records and the standalone ODAQ sidecar. In a directory containing the downloaded archives, use the same command with the path to [checksums.sha256](checksums.sha256).

```sh
sha256sum --strict --check record.sha256
sha256sum --strict --check odaq.sha256
```
