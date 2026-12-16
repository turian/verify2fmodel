# torch2fmodel 0.9.1 qualification

We compared the installed [torch2fmodel 0.9.1](https://pypi.org/project/torch2fmodel/0.9.1/#files) wheel with McGill PQevalAudio Basic v1r0 on Linux x86-64. The [archive hashes](checksums.sha256) identify the exact wheel and source distribution. The [qualification run](https://github.com/turian/torch2fmodel/actions/runs/49720767660/attempts/1) used [this product revision](https://github.com/turian/torch2fmodel/tree/006510aff001707d1a0967596a7a48bbf59bc39c).

## What did we compare?

- In the [reference CPU environment](evidence.json) we used Python 3.12.12, Torch 2.13.0+cpu and one Torch thread. Scalar and batch calls each matched all 182 published SASSEC scores to three decimal places. Both differed from the original raw and clipped scores by at most 2.14 × 10⁻¹⁴. We checked 2,748 retained frames in six of these pairs.
- In the [independent replay](independent.json) we retained 63 of 64 frames on a synthetic stereo pair. We observed a score of 57.23275430556345. The checker rejected reordered or missing rows, a changed wheel hash and a wrong installed score. Restoring the installation restored agreement.
- In the [compatibility matrix](matrix.json) six installations each passed 31 tests and 39 README examples outside the checkout. These jobs checked the origins of 15 installed modules and rejected a checkout substitution. The [separate rehearsal](https://github.com/turian/torch2fmodel/actions/runs/49717918322) installed both the source distribution and the wheel with the same archive hashes.

## Full ODAQ comparison

On [210 ODAQ v1 and BSU trials](odaq.json) we compared 194 distinct decoded pairs and 22 references. Across all trials we retained 121,191 frames. The [original driver](https://github.com/turian/torch2fmodel/actions/runs/49720767660/job/153166413222) ran under GNU Octave 8.4.0. The maximum absolute errors were at most 3.56 × 10⁻¹⁴ for AvgModDiff1B, 4.45 × 10⁻¹⁶ for ADBB and 2.85 × 10⁻¹⁴ for each score. We used no listener ratings.

The ODAQ runtime field `observer_revision` identifies the [historical product checkout](https://github.com/turian/torch2fmodel/tree/491f4d35d0210c5cdd0daead2003980547bd8a46). The [workflow](https://github.com/turian/verify2fmodel/blob/a2efe7f6944db7355dfbcae6abcd4850d427b6fb/.github/workflows/odaq.yml) pins the Python observer separately.

## Limits on agreement

On a sustained stereo fixture, [scalar and batch CPU gradients](evidence.json) differed beyond tolerance at 41,495 of 131,072 coordinates. The largest absolute difference was about 2.15 × 10⁻⁶. In a [separate comparison on one runner](https://github.com/turian/torch2fmodel/actions/runs/49721974691/job/153167459747), both 0.9.0 and 0.9.1 gave the same probe output with 29,165 differences each. The counts alone do not establish a change between versions.

The [40 GB and 80 GB A100 checks](cuda.json) reproduced the 182 published scores. Both failed the strict sign comparison at frame 84 in three of five frozen cases. On the 40 GB A100 we found 189 differing signs, including 141 changes in which input was louder. The affected cells had zero detection probability and zero steps. The five raw and clipped scores differed from McGill by at most 1.43 × 10⁻¹⁴. Both GPUs had 59,804 gradient differences on the sustained fixture. The asymmetric probes passed.

We used the [pinned checker](https://github.com/turian/torch2fmodel/blob/006510aff001707d1a0967596a7a48bbf59bc39c/experiments/cuda/check_wheel.py) on the 40 GB A100. The [additional 80 GB measurement](https://github.com/turian/torch2fmodel/issues/277#issuecomment-7760967284) changed only its memory check and the diagnostic message. Neither result supports exact CPU and CUDA branch agreement.

## Check the record

We ran the [independent verifier revision](https://github.com/turian/verify2fmodel/tree/a2efe7f6944db7355dfbcae6abcd4850d427b6fb) with a separately pinned [Python observer](https://github.com/turian/torch2fmodel/tree/b521e8218ca5c45c7656f5a2fdabf150ac8d0c9b/experiments/verification). The later verifier tag includes these results. The [manifest](qualification.json) binds the product commit, run, verifier, archives and CPU evidence. We preserve the two replay receipts including their final newlines.

In this directory, check the saved records. In a directory containing the downloaded archives, use the same command with the path to [checksums.sha256](checksums.sha256).

```sh
sha256sum --strict --check record.sha256
```
