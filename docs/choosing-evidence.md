# What would a proof tell us about 2f?

A score of 100 can mean that the scorer saw no active frames. Suppose we
change the schedule so that every sample lies in a frame. Which part of
the original problem does that solve?

## Choose evidence for the decision

| Question | Evidence we would seek |
| --- | --- |
| Can a partial last hop escape every scheduled window? | [Prove coverage for every length of at least 1,024 samples](https://github.com/turian/verify2fmodel/blob/v0.9.6/formal/lean/Model.lean#L37-L46). Shorter inputs fall outside this result. The [prototype test](https://github.com/turian/torch2fmodel/blob/1308af7cd1cd0a7480cff69e4ccb654d7b380506/tests/test_full_clip.py#L97-L106) expects rejection at 1,023 samples and one retained frame at 1,024. |
| Does a covered sample contribute? | Determine its weight in every retained window. [A Hann endpoint can have zero weight](https://github.com/turian/verify2fmodel/blob/v0.9.6/formal/lean/Model.lean#L360-L368). Test the actual read plan, padding and window with an impulse and a nearby interior control. |
| Does the contribution change a score? | Replay [the two schedules](../verification/README.md#compare-the-historical-and-full-clip-schedules). Inspect the retained frames, both features and the raw score before clipping. |
| Does a changed score better predict perception? | Compare predictions against held-out listening judgments for the intended task. Agreement with McGill establishes compatibility on the tested cases. |

## Identify the claim that generalizes

A one-sample delay can move the historical onset 2,043 samples earlier.
The [bound and the example attaining it](https://github.com/turian/verify2fmodel/blob/v0.9.6/formal/lean/McGillBlock.lean#L89-L110)
belong together. One rules out a larger lag relative to the earliest
complete hit, and the other rules out a smaller universal bound. An isolated
example that repeats a [reverse-scan regression](../formal/rust/tests/reverse.rs)
adds less when the [general endpoint theorem](../formal/lean/ReverseEndpoint.lean)
already covers that input.

For [the extracted gate](../formal/aeneas/GateRefinement.lean), five signed
samples are inputs. We can prove the threshold decision across the whole
domain and break the proof by accepting equality. A scanner that skips the
last window still passes this gate proof. We [prove the extracted scans
separately](scanner.md), test them with exactly one hit at the last cursor, and
compare the retained frames of the installed selector on generated references.

## Decide whether to keep a proof

Following [Hillel Wayne’s critique](https://buttondown.com/hillelwayne/archive/formal-methods-theater/),
we start by describing a plausible mistake and the decision it would change.
We read the statement without its proof, find an input satisfying the
hypotheses, and ask whether the wrong design could satisfy them too.
If the difficult part is a premise, we check that premise or narrow the claim.

We keep short lemmas that support a larger result, establish a sharp bound,
or connect the mathematics to code. Before retiring a proof, we check its
callers, downstream imports, independent statement checks and negative
controls. We preserve useful examples in executable tests and say exactly
which guarantee we are giving up. We rerun the planted errors and check
that each one still fails at the intended assertion. A count of theorems cannot measure that loss.
