# torch2fmodel 0.9.0 qualification

**The [public candidate passed qualification](https://github.com/turian/torch2fmodel/actions/runs/49541653586/attempts/1).**
The [public reinstall](https://github.com/turian/torch2fmodel/actions/runs/49610755898/job/152780027081)
checked both [PyPI downloads](https://pypi.org/project/torch2fmodel/0.9.0/#files)
against the qualified hashes, installed the served wheel and ran 37 examples.

We tested [one distribution build](https://github.com/turian/torch2fmodel/actions/runs/49541653586/attempts/1)
from [commit `db8aaf3b7fcc`](https://github.com/turian/torch2fmodel/tree/db8aaf3b7fcc9f891ed99d7ac1905360dbef516f).
The [two archive hashes](checksums.sha256) identify the files. The score
reproduces a historical implementation on the measured inputs. Exact CUDA
branch agreement and full samplewise gradient agreement failed.

## What passed?

| Observation | Coverage and result |
| --- | --- |
| [Installed CPU wheel](evidence.json) | The scalar and batch calls each reproduced all 182 published SASSEC scores across 14 references. Both returned 100 for all 14 identities. Maximum raw error against McGill was 2.84 × 10⁻¹⁴. |
| [Original-driver observations](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152532373894) | We checked 2,748 retained observations on six of those pairs, 763 on five frozen stereo cases, and 353 across five genuine mono cases and a duplicated stereo control. |
| [Independent replay](independent.json) | A separate Rust checker matched 64 reads, 63 retained frames, both features and raw score 57.23275430556345. It rejected reordered or missing observations, a changed digest and a deliberately incorrect installed scorer. Restoring the wheel recovered the result. |
| [CPU and A100 gradients](cuda.json) | On the fixed path, backward agreed with centered differences. Detaching the state at a chunk boundary reduced the later-band derivative from about 46.3 million to zero. Restoring the state restored the derivative. Neighboring examples had zero gradient. |

We [installed the same wheel six times](matrix.json) on Linux x86-64 with Torch 2.13.0+cpu and Python
3.11.14, 3.12.12, 3.13.9, 3.14.0 and 3.15.0. We also tested 3.13.18 with
Torch 2.15.0+cpu. The full CPU comparison used 3.12.12 with one Torch thread.
Each job verified all 15 installed module origins, rejected a checkout
substitution, restored the installation and passed the same 26 named tests
and 37 quickstart examples outside the checkout. The matrix records the
observed versions, job IDs and test names from the six logs. The other five
jobs cover API compatibility. In the [Torch 2.15 job](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152532373898),
the synthetic 63-frame comparison matched the original raw score within
2 × 10⁻¹⁴. At exactly 0 and 100 the clamp derivative was zero on 2.15
and one on 2.13. We make no claim about other
operating systems or every combination allowed by the metadata.

We used McGill PQevalAudio Basic v1r0 under GNU Octave 8.4.0. Absolute error
limits were 10⁻⁸ for AvgModDiff1B, 10⁻⁹ for ADBB and 4 × 10⁻⁸ for either
score. The 168 interior SASSEC targets also require an absolute difference
of at most 0.0005 from the published decimal. The six detailed cases overlap
the 182-pair set. The [CPU record](evidence.json) includes input fingerprints,
observed maxima, environments and controls.

## How close were the ODAQ scores?

We checked the [same installed wheel](odaq.json) against the [original driver](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152536615932)
on 210 ODAQ v1 and BSU trials. The 194 distinct decoded pairs span 22
references. Counting repeated trials gives 121,191 retained frames.
We compared both features and scores without using listening grades.

| Maximum absolute error, rounded up | AvgModDiff1B | ADBB | Raw score | Clipped score |
| --- | ---: | ---: | ---: | ---: |
| CPU against original | 3.56 × 10⁻¹⁴ | 4.45 × 10⁻¹⁶ | 2.85 × 10⁻¹⁴ | 2.85 × 10⁻¹⁴ |
| Scalar against batch CPU | 1.43 × 10⁻¹⁴ | 4.45 × 10⁻¹⁶ | 1.43 × 10⁻¹⁴ | 1.43 × 10⁻¹⁴ |

We retain only the aggregate result. Reproduction requires
[permitted noncommercial access and the pinned decoder](../../../adapters/odaq/README.md).
These recordings had already been used during development.

## What do these numbers cover?

The [research index](https://github.com/turian/torch2fmodel/blob/db8aaf3b7fcc9f891ed99d7ac1905360dbef516f/docs/verification.md)
separates 188 supplied feature pairs from waveform execution. It also
identifies the 12 fixed and 32 structured probes, 14 real frame schedules
and the historical Rust onset theorem with its 2,043-sample bound.
On SASSEC the largest absolute errors in AvgModDiff1B were
1.14 × 10⁻¹³ for scalar CPU and 1.71 × 10⁻¹³ for batch CPU. Both modes
differed from the original ADBB by at most 4.45 × 10⁻¹⁶.

## Limits on agreement

On the [A100-SXM4-40GB](https://github.com/turian/torch2fmodel/issues/136#issuecomment-7733995254)
with Torch 2.13.0+cu126, all 182 scores met the same numerical criteria. The
strict branch comparison failed first at frame 84, channel 0, band 107 on
frozen cases A, B and C. The diagnostic found 189 differences in sign and
141 changes to the detector exponent decision. All 189 affected bands gave
zero probability and zero disturbance steps on both devices. No pooled
detection changed. The diagnostic preserves the failure.

At absolute-value ties the sustained waveform's raw gradient failed the
original coordinatewise tolerance at 29,165 of 131,072 samples on CPU and
59,804 on the A100, with a maximum difference of 2.15 × 10⁻⁶ in both cases.
The asymmetric control passed in both batch orders. The CPU job labels CUDA
unmeasured in its own output. The separate [GPU result](cuda.json) comes
from the same wheel and records both exit codes. We ran that GPU test
on [the earlier commit](https://github.com/turian/torch2fmodel/commit/7d41aacdf1c23d6891f7e429d2929910298824c2).
[The compatibility update](https://github.com/turian/torch2fmodel/pull/262)
changed tests and documentation. We checked that the wheel and sdist from
the new build have exactly the earlier SHA-256 hashes. We did not repeat
the GPU run.

This evidence covers the 2f-model's two features and score. It establishes
neither full PEAQ conformance nor a listening or training result. Our
[formal checks](../../../docs/omnibus.md) apply to discrete models and
selected extracted Rust computations.

## Check the artifacts

Run the first command in this directory. For the second, point `dist`
at a directory containing the two original archives. Both commands work
offline and leave the files unchanged.

```sh
sha256sum --check record.sha256
record=$PWD
(cd "${dist:?directory containing wheel and sdist}" && sha256sum --check "$record/checksums.sha256")
```

We retain the producer's [manifest](qualification.json) and CPU evidence as
emitted. [The independent workflow](https://github.com/turian/verify2fmodel/tree/ad8246a21c2c8f405012b760e1a99446313bfd60/adapters/release)
checked the wheel separately and authenticated the source archive by digest.
The [implementation runbook](https://github.com/turian/torch2fmodel/blob/db8aaf3b7fcc9f891ed99d7ac1905360dbef516f/docs/release.md)
describes the original build and commands. Qualification and [publication](https://github.com/turian/torch2fmodel/issues/142)
are separate steps. The transient CI bundle expires after one day.
