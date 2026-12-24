import Model

/-! Evaluate the definitions named in our theorems on the inputs we also give the
installed wheel. `verification/exact_models.rs` writes the inputs, runs nothing here
and compares the two answers. We copy no definition. Where a rule below is a new name
for an expression in a theorem, an `example` derives its meaning from that theorem.

We trust the parser, `encode` and Lean's evaluator. The proofs do not cover them. -/

open WeightedMean

private instance (a : Frac) : Decidable (Frac.pos a) := inferInstanceAs (Decidable (0 < a.num))

/-! ## Exact inputs and rounded outputs -/

private def hexValue (word : String) : Nat :=
  word.foldl (fun n c =>
    16 * n + (if c.isDigit then c.toNat - '0'.toNat else c.toNat - 'a'.toNat + 10)) 0

private def fraction (num den : Int) : Frac :=
  if h : 0 < den then ⟨num, den, h⟩ else Frac.zero

/-- The exact rational value of a finite binary64 encoding. -/
private def decode (word : String) : Frac :=
  let bits := hexValue word
  let exponent : Nat := bits / 2 ^ 52 % 2048
  let field : Nat := bits % 2 ^ 52
  -- The value is `m * 2 ^ (e - 1075)`.
  let e := if exponent = 0 then 1 else exponent
  let m : Nat := if exponent = 0 then field else field + 2 ^ 52
  let signed : Int := if bits < 2 ^ 63 then (m : Int) else -(m : Int)
  if 1075 ≤ e then fraction (signed * 2 ^ (e - 1075)) 1 else fraction signed (2 ^ (1075 - e))

private def hexWord (bits : Nat) : String :=
  let digits := (Nat.toDigits 16 bits).map Char.toString
  String.join (List.replicate (16 - digits.length) "0" ++ digits)

/-- The nearest binary64 encoding, with ties to even and overflow to infinity. -/
private def encode (num : Int) (den : Nat) : String :=
  let n := num.natAbs
  if n = 0 then hexWord 0 else
  let scaled (s : Int) : Nat × Nat :=
    if 0 ≤ s then (n * 2 ^ s.toNat, den) else (n, den * 2 ^ (-s).toNat)
  let quotient (s : Int) := (scaled s).1 / (scaled s).2
  -- Choose the scale that leaves 53 bits, or fewer for a subnormal.
  let high : Int := 53 - (Nat.log2 n : Int) + (Nat.log2 den : Int)
  let s := min 1074 (if quotient high < 2 ^ 53 then high else high - 1)
  let (a, b) := scaled s
  let q := a / b
  let up := decide (b < 2 * (a % b)) || (decide (b = 2 * (a % b)) && q % 2 == 1)
  let bits := (1074 - s).toNat * 2 ^ 52 + q + (if up then 1 else 0)
  hexWord ((if num < 0 then 2 ^ 63 else 0) + min bits (2047 * 2 ^ 52))

private def encodeFrac (f : Frac) : String := encode f.num f.den.toNat
private def encodeRat (r : Rat) : String := encode r.num r.den

-- The rounding we rely on, at ordinary, tied, subnormal and overflowing values.
#guard encode 1 1 == "3ff0000000000000"
#guard encode (-1) 10 == "bfb999999999999a"
#guard encode (2 ^ 53 + 1) 1 == "4340000000000000"
#guard encode (2 ^ 53 + 3) 1 == "4340000000000002"
#guard encode (2 ^ 54 - 1) 1 == "4350000000000000"
#guard encode 3 (2 ^ 1074) == "0000000000000003"
#guard encode (2 ^ 1024) 1 == "7ff0000000000000"
#guard ["3fb999999999999a", "bff8000000000000", "0000000000000003", "7fefffffffffffff"].all
  fun word => encodeFrac (decode word) == word

/-! ## Metric totals

A state is a sum of integer scores and a count. -/

private abbrev Total := Nat × Nat

private instance (s : Total) : Decidable (MetricState.stateConsistent s.1 s.2) :=
  inferInstanceAs (Decidable (s.2 = 0 → s.1 = 0))

/-- The guard on one count addition, written as in `checked_int64_add_precondition`. -/
private def addable (current added : Nat) : Bool :=
  decide (current ≤ MetricState.int64Max - added)

example (a b : Nat) (ha : a ≤ MetricState.int64Max) (hb : b ≤ MetricState.int64Max) :
    addable a b = true ↔ a + b ≤ MetricState.int64Max := by
  simp only [addable, decide_eq_true_eq]
  exact (MetricState.checked_int64_add_precondition a b ha hb).1.symm

/-- The guard on a sum over ranks, written as in `metric_rank_prefix_bound`. -/
private def fits (counts : List Nat) : Bool := decide (counts.sum ≤ MetricState.int64Max)

example (counts : List Nat) :
    fits counts = true ↔
      ∀ front back, counts = front ++ back → front.sum ≤ MetricState.int64Max := by
  simp only [fits, decide_eq_true_eq]
  exact (MetricState.metric_rank_prefix_bound counts).symm

/-- A merge that passes both guards keeps a consistent state consistent. -/
example (s t : Total) (hs : MetricState.stateConsistent s.1 s.2)
    (ht : MetricState.stateConsistent t.1 t.2) :
    MetricState.stateConsistent (s.1 + t.1) (s.2 + t.2) :=
  (MetricState.metric_state_consistency_preserved s.1 s.2 t.1 t.2 hs ht).2.2.2.1

/-- Average the ranks' own means with their counts as weights. An empty rank has weight zero. -/
private def pooledMean (ranks : List Total) : String :=
  let obs := ranks.map fun (sum, count) => (fraction sum count, fraction count 1)
  if h : Frac.pos (WeightedMean.weightSum obs) then encodeFrac (WeightedMean.weightedMean obs h)
  else "nan"

private structure Metric where
  state : Total := (0, 0)
  ranks : List Total := [(0, 0)]
  accepted : List Bool := []
  mean : Bool := true

private def Metric.step (m : Metric) (name : String) (totals : List Total) : Metric :=
  let answer (ok : Bool) (state : Total) : Metric :=
    if ok then { m with state, ranks := [state], accepted := m.accepted ++ [true] }
    else { m with accepted := m.accepted ++ [false] }
  let valid (s : Total) := decide (MetricState.stateConsistent s.1 s.2)
  match name, totals with
  | "load", [s] => answer (valid s) s
  | "merge", [s] => answer (valid s && addable m.state.2 s.2) (m.state.1 + s.1, m.state.2 + s.2)
  | "reset", _ => answer true (0, 0)
  | "sync", mine :: _ =>
    if fits (totals.map Prod.snd) then
      { m with
        state := ((totals.map Prod.fst).sum, (totals.map Prod.snd).sum)
        ranks := totals, accepted := m.accepted ++ [true] }
    else { m with state := mine, ranks := [mine], accepted := m.accepted ++ [false], mean := false }
  | _, _ => { m with accepted := [] }

/-! ## Retained frames

The first hit of each channel gives the start and the last hit in either gives the end.
The claim about the extracted Rust scan uses the same `McGillBlock.onset`. -/

/-- Whether frame `k` is retained, written as in `retained_frames`. -/
private def kept (l u k : Nat) : Bool :=
  decide (l ≤ Verification.halfEnd k ∧ Verification.halfEnd k ≤ u)

example (l u k : Nat) (h : l ≤ u) :
    kept l u k = true ↔ l / 1024 ≤ k ∧ k < (u + 1) / 1024 := by
  simp only [kept, decide_eq_true_eq]
  exact (Verification.retained_frames l u k h).1.symm

private def frames (left right : Array Int16) : String × List Nat :=
  let n := left.size
  let start (x : Array Int16) := (FirstSlice.PcmBounds.starts (x.toList.map fun s => (s, 0))).head?
  let sample (x : Array Int16) (i : Nat) : Int16 := x.getD i 0
  match McGillBlock.onset (start left) (start right),
      FirstSlice.Historical.upper (sample left) (sample right) n with
  | some l, some u =>
    (s!"{l},{u}", (List.range (n / 1024 + 2)).filter (kept l u))
  | _, _ => ("0,0", [])

/-! ## Input lines -/

private def commas (text : String) : List String :=
  if text = "-" then [] else (text.splitOn ",")

private def total (text : String) : Total :=
  match text.splitOn "/" with
  | [a, b] => (a.toNat!, b.toNat!)
  | _ => (0, 0)

private def channel (n : Nat) (runs : String) : Array Int16 := Id.run do
  let mut pcm := Array.replicate n (0 : Int16)
  for run in commas runs do
    if let [lo, hi, level] := run.splitOn "/" then
      for i in [lo.toNat!:hi.toNat!] do
        pcm := pcm.set! i (Int16.ofInt level.toInt!)
  return pcm

private def joined (items : List String) : String :=
  if items.isEmpty then "-" else String.intercalate "," items

private def answer (words : List String) : Option (List String) :=
  match words with
  | "metric" :: steps =>
    let m := steps.foldl (fun m step =>
      match step.splitOn ":" with
      | [name, totals] => m.step name ((commas totals).map total)
      | _ => { m with accepted := [] }) ({} : Metric)
    some [joined (m.accepted.map fun ok => if ok then "accept" else "reject"), toString m.state.1,
      toString m.state.2, if m.mean then pooledMean m.ranks else "reject"]
  | ["weighted", x, w, dw] =>
    let x := (commas x).map decode
    let w := (commas w).map decode
    let dw := (commas dw).map decode
    let obs := x.zip w
    if h : Frac.pos (WeightedMean.weightSum obs) then
      let mean := WeightedMean.weightedMean obs h
      let whole := WeightedMean.weightSum obs
      some [encodeFrac mean,
        joined (x.map fun xi => encodeFrac (WeightedMean.weightGrad xi mean whole h)),
        encodeFrac (WeightedMean.jvpWeight (x.zip dw) mean whole h)]
    else none
  | ["score", x, d] =>
    let exact (word : String) : Rat := mkRat (decode word).num (decode word).den.toNat
    let raw := Verification.rawScore (exact x) (exact d)
    some [encodeRat raw, encodeRat (Verification.clip raw)]
  | ["frames", n, left, right] =>
    let (bounds, kept) := frames (channel n.toNat! left) (channel n.toNat! right)
    some [bounds, joined (kept.map toString)]
  | ["bin", k, lo, hi] =>
    some [encode (BandGeometry.binNumerator k.toNat! lo.toInt! hi.toInt!) BandGeometry.binWidth.toNat]
  | _ => none

def main (paths : List String) : IO Unit := do
  let [path] := paths | throw (IO.userError "expected one input file")
  for line in (← IO.FS.readFile path).splitOn "\n" do
    if line ≠ "" then
      let id :: words := line.splitOn " " | throw (IO.userError line)
      let some fields := answer words | throw (IO.userError s!"unsupported input {line}")
      IO.println (String.intercalate " " (id :: fields))
