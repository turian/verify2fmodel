# Which Rust scan does the proof cover?

We regenerate two translations from [the verifier source](../formal/rust/src/lib.rs).
[The replay](../formal/aeneas/scanner.rs) follows the gate checks in
[the extraction workflow](../.github/workflows/extraction.yml). We adapted the
[archived proofs](https://github.com/turian/torch2fmodel/tree/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/aeneas)
and [publication definitions](https://github.com/turian/torch2fmodel/tree/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only)
to the current gate, PCM magnitude and McGill block definitions. We omit
the archived fixed-hop examples and unrelated helpers.

* [Publication claim](../formal/scanner/PublicationClaim.lean).
  For aligned signed PCM16 slices, the [onset](../formal/scanner/PaperPublic.lean)
  and [inclusive end](../formal/scanner/End.lean) correspond to the first and last
  complete five-sample hits. Comparator checks the onset frame
  formula `i / 1024 - 1` with saturating subtraction. We check coverage and
  minimality when we build [Frame.lean](../formal/scanner/Frame.lean).
  Those two lemmas are outside the independent Comparator targets.
  The high endpoint assumes the caller reverses both channels. The proof relates
  planar signed inputs to an offset-binary stereo list. It includes silence
  and files shorter than five samples.
* [Historical claim](../formal/scanner/HistoricalClaim.lean).
  For aligned channels of at least five samples, the [forward scan](../formal/scanner/PublicHistorical.lean)
  selects the later available channel start in the first active block and reports
  both channel starts. The onset can lag the earliest channel by up to 2,043
  samples. A hit at zero is distinct from absence in this Rust result.

We freeze the statements and definitions separately from the solutions.
The challenge files contain statement stubs for Comparator only.
We require all six kernel receipts, accept a provable narrowing to identical
channels against its matching challenge and require the original challenge
to reject it. We omit each scan’s last cursor, change overlap rounding and choose
the earlier channel in separate Rust mutations. We require the
[native observations](../formal/scanner/cursors.rs) to change, regenerate
the translation and check the affected proof fails. We restore the source,
compare the translation byte for byte and repeat the kernel replay.
The gate already checks equality at 200 counts.

We trust the pinned translation and primitive semantics. Rust tests cover
mismatched channels, historical short inputs and the tight delay witness.
The historical upper endpoint, final retained indices, installed PyTorch
code, signal processing and listener preference are outside these theorems.

## Does the installed frame selector follow the same rule?

We call the public `mcgill_frames` selector in the released CPU wheel on
[generated references](../src/bin/endpoint-sweep.rs). The waveform scorer
shares its internal range calculation through a separate read plan. This sweep
does not observe that route, so a mistake confined to the read plan would pass.
We observe the scorer's actual reads on 121 mono cases in
[the window check](../src/bin/window-support.rs). The independent rule returns the start from the first
active block and the end from the last qualifying window in either channel. A
file of one to four samples counts as one window by convention. The backward block positions
do not enter this rule. Agreement therefore also tests that they are immaterial.
We already compare the two end rules on [native Rust inputs](../formal/rust/tests/reverse.rs)
and prove the [greatest complete end](../formal/lean/ReverseEndpoint.lean) in the model.

[The workflow](../.github/workflows/window-support.yml) replays one fixed and
one new seed weekly and compares both endpoints and every retained index. The
same observations must contradict seven wrong rules, including an earlier
channel, a different block stride and a lost final sample. Ignoring files under
five samples changes the reported endpoints but never the retained frames. This
is finite evidence about one selector on CPU, before any signal processing.

See [the scanner investigation](https://github.com/turian/verify2fmodel/issues/423).
