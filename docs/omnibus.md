# Research guide

Start with the [verification roadmap](https://github.com/turian/verify2fmodel/issues/1) for the current scope and
the [product release tracker](https://github.com/turian-2027/2f-model/issues/138) for the installation and release gates.
The issue links below connect each task to its original observations.

## Reproduce a result

| Task | Where to start |
| --- | --- |
| Set up the Rust workspace and Lean toolchain | [Workspace and CI](https://github.com/turian/verify2fmodel/issues/2) and [Source and artifact permissions](https://github.com/turian/verify2fmodel/issues/3) |
| Inspect a discrete claim | [Extraction and mutation replay](https://github.com/turian/verify2fmodel/issues/4) and [Historical upper endpoint](https://github.com/turian/verify2fmodel/issues/5) |
| Compare another implementation | [Portable fixtures](https://github.com/turian/verify2fmodel/issues/6) and [Revision-specific comparisons](https://github.com/turian/verify2fmodel/issues/9) |
| Check distributed code | [Independent wheel replay](https://github.com/turian/verify2fmodel/issues/7) and [Product artifact checks](https://github.com/turian-2027/2f-model/issues/140) |
| Interpret a close numerical decision | [Branch margins](https://github.com/turian/verify2fmodel/issues/8) |

## Distinguishing cases

The [padded final frame](https://github.com/turian/verify2fmodel/issues/10), [staggered stereo onset](https://github.com/turian/verify2fmodel/issues/12) and
[last complete frame](https://github.com/turian/verify2fmodel/issues/13) each test a different decision. We can replay
the [critical-band geometry](https://github.com/turian/verify2fmodel/issues/14) and [feature-level differences](https://github.com/turian/verify2fmodel/issues/16)
separately. Google’s [external 2f comparator](https://github.com/turian/verify2fmodel/issues/15) is distinct from
[Zimtohrli itself](https://github.com/turian/verifyzimtohrli/issues/1).

## What is available

Run `make help` for the current entry points. The executable suite is still
planned. Unsupported targets return an error. The [research preview](https://github.com/turian/verify2fmodel/issues/17)
will use frozen evidence and stay private until cleared for publication.

[Back to the project](../README.md)
