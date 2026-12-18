import Lean
import Model

/-!
We test what the frozen model statements mean without changing them. Nothing
here is imported by `Challenge.lean` or `Model.lean`, so Comparator checks the
frozen statements independently of these probes.

* L1: the Lake package sets `autoImplicit` and `relaxedAutoImplicit` to false.
  Lean 4.36.0 defaults both to true. If any model or challenge statement had
  bound a name automatically, its build would now fail with an unknown
  identifier. We probe that the option is off and show the hazard it removes.
* L2, L3: an inhabitant of each hypothesis and a counterexample without it,
  or a proof that the hypothesis is redundant.
* L5, L6: the reverse scan reads only the prefix `[0, n)`, and for `n ≤ 4` both
  publication models report no activity. The McGill rule differs there.
* VF4, VF8: a threshold table and an exhaustive two-impulse onset grid
  compared with independently computed bounds.
-/

open Lean Elab Command in
run_cmd do
  let opts ← getOptions
  if Lean.Elab.autoImplicit.get opts || Lean.Elab.relaxedAutoImplicit.get opts then
    throwError "lakefile.toml must set autoImplicit and relaxedAutoImplicit to false"

-- The probe reads the option that the elaborator uses, so it can fail.
set_option autoImplicit true in
open Lean Elab Command in
run_cmd do
  unless Lean.Elab.autoImplicit.get (← getOptions) do
    throwError "the option probe did not observe set_option"

namespace FirstSlice.Historical.Checks

/-! ## L5 · Locality of the reverse scan -/

/-- A complete window starting at `i` reads only samples below `n`. -/
theorem mass_local (x x' : Channel) (n i : Nat) (same : ∀ j, j < n → x j = x' j)
    (inside : i + 4 < n) : mass x i = mass x' i := by
  unfold mass
  rw [same i (by omega), same (i + 1) (by omega), same (i + 2) (by omega),
    same (i + 3) (by omega), same (i + 4) (by omega)]

theorem rev_local (x x' : Channel) (n : Nat) (same : ∀ j, j < n → x j = x' j) :
    ∀ j, j < n → rev n x j = rev n x' j :=
  fun j below => same (n - 1 - j) (by omega)

private theorem scan_local (l l' r r' : Channel) (n : Nat)
    (hl : ∀ j, j < n → l j = l' j) (hr : ∀ j, j < n → r j = r' j) (d k : Nat)
    (span : d + k + 4 ≤ n) : scan l r n d k = scan l' r' n d k := by
  induction k generalizing d with
  | zero => rfl
  | succ k ih =>
    have same : hit (rev n l) (rev n r) d = hit (rev n l') (rev n r') d := by
      unfold hit
      rw [mass_local (rev n l) (rev n l') n d (rev_local l l' n hl) (by omega),
        mass_local (rev n r) (rev n r') n d (rev_local r r' n hr) (by omega)]
    rw [scan, scan, same, ih (d + 1) (by omega)]

/-- Channels that agree below `n` give the same upper endpoint. Samples at or
beyond `n` are never read, including for `n ≤ 4`. -/
theorem upper_local (l l' r r' : Channel) (n : Nat)
    (hl : ∀ j, j < n → l j = l' j) (hr : ∀ j, j < n → r j = r' j) :
    upper l r n = upper l' r' n := by
  unfold upper
  cases h : n - 4 with
  | zero => rfl
  | succ k => exact scan_local l l' r r' n hl hr 0 (k + 1) (by omega)

theorem eligible_local (l l' r r' : Channel) (n : Nat)
    (hl : ∀ j, j < n → l j = l' j) (hr : ∀ j, j < n → r j = r' j) (e : Nat) :
    Eligible l r n e ↔ Eligible l' r' n e := by
  constructor
  · rintro ⟨lo, hi, active⟩
    rw [mass_local l l' n (e - 4) hl (by omega), mass_local r r' n (e - 4) hr (by omega)]
      at active
    exact ⟨lo, hi, active⟩
  · rintro ⟨lo, hi, active⟩
    rw [← mass_local l l' n (e - 4) hl (by omega), ← mass_local r r' n (e - 4) hr (by omega)]
      at active
    exact ⟨lo, hi, active⟩

theorem correct_local (l l' r r' : Channel) (n : Nat)
    (hl : ∀ j, j < n → l j = l' j) (hr : ∀ j, j < n → r j = r' j) (result : Option Nat) :
    Correct l r n result ↔ Correct l' r' n result := by
  have elig := eligible_local l l' r r' n hl hr
  cases result with
  | none =>
    constructor
    · exact fun h e he => h e ((elig e).2 he)
    · exact fun h e he => h e ((elig e).1 he)
  | some u =>
    constructor
    · rintro ⟨hu, greatest⟩
      exact ⟨(elig u).1 hu, fun e he => greatest e ((elig e).2 he)⟩
    · rintro ⟨hu, greatest⟩
      exact ⟨(elig u).2 hu, fun e he => greatest e ((elig e).1 he)⟩

/-- The conclusion of `reverse_correct` reads only the prefix `[0, n)`. -/
theorem reverse_correct_local (l l' r r' : Channel) (n : Nat)
    (hl : ∀ j, j < n → l j = l' j) (hr : ∀ j, j < n → r j = r' j) :
    Correct l r n (upper l r n) ↔ Correct l' r' n (upper l' r' n) := by
  rw [upper_local l l' r r' n hl hr]
  exact correct_local l l' r r' n hl hr _

/-- `rev n x j` truncates `n - 1 - j` to zero, so for `j ≥ n - 1` it reads
sample 0. At `j = n - 1` the last window reads sample 0 legitimately. For
`j ≥ n` the read would land inside the prefix, so locality alone cannot
exclude it; `upper_cursors` below does. -/
theorem rev_at_or_beyond_last (n j : Nat) (x : Channel) (past : n ≤ j + 1) :
    rev n x j = x 0 := by
  show x (n - 1 - j) = x 0
  rw [show n - 1 - j = 0 by omega]

/-- The scan with its window test supplied as a function of the cursor. -/
def scanWith (test : Nat → Bool) (n : Nat) : Nat → Nat → Option Nat
  | _, 0 => none
  | d, k + 1 => if test d then some (n - 1 - d) else scanWith test n (d + 1) k

theorem scan_eq_scanWith (l r : Channel) (n d k : Nat) :
    scan l r n d k = scanWith (hit (rev n l) (rev n r)) n d k := by
  induction k generalizing d with
  | zero => rfl
  | succ k ih => rw [scan, scanWith, ih]

/-- Tests that agree at every cursor `c` with `c + 4 ≤ n - 1` give the same scan. -/
theorem scanWith_cursors (t t' : Nat → Bool) (n d k : Nat) (span : d + k + 4 ≤ n)
    (agree : ∀ c, c + 4 ≤ n - 1 → t c = t' c) : scanWith t n d k = scanWith t' n d k := by
  induction k generalizing d with
  | zero => rfl
  | succ k ih => rw [scanWith, scanWith, agree d (by omega), ih (d + 1) (by omega)]

/-- VF2. `upper` is unchanged when the window test is replaced arbitrarily at every
cursor `c` with `c + 4 > n - 1`. The scan therefore evaluates only windows whose
reversed indices `c, …, c + 4` lie in `[0, n - 1]`, so it never reads a reversed
index `≥ n` and the reversed sample index `n - 1 - j` never relies on truncated
subtraction. The fuel `n - 4` in `upper` (which itself truncates to zero for
`n ≤ 3`) is what bounds the cursor. -/
theorem upper_cursors (l r : Channel) (n : Nat) (t : Nat → Bool)
    (agree : ∀ c, c + 4 ≤ n - 1 → t c = hit (rev n l) (rev n r) c) :
    upper l r n = scanWith t n 0 (n - 4) := by
  unfold upper
  rw [scan_eq_scanWith]
  cases h : n - 4 with
  | zero => rfl
  | succ k =>
    exact scanWith_cursors _ _ n 0 (k + 1) (by omega) (fun c hc => (agree c hc).symm)

/-- The bound `c + 4 ≤ n - 1` is tight: strengthening the agreement hypothesis of
`upper_cursors` to `c + 4 < n - 1` is false at `n = 5`, where cursor 0 has
`c + 4 = n - 1` and decides the result. -/
theorem cursorBoundTight :
    ¬ ∀ (l r : Channel) (n : Nat) (t : Nat → Bool),
      (∀ c : Nat, c + 4 < n - 1 → t c = hit (rev n l) (rev n r) c) →
      upper l r n = scanWith t n 0 (n - 4) := by
  intro h
  have vacuous : ∀ c : Nat, c + 4 < 5 - 1 →
      decide (c = 0) = hit (rev 5 (fun _ => 0)) (rev 5 (fun _ => 0)) c := by
    intro c hc
    omega
  have eq := h (fun _ => 0) (fun _ => 0) 5 (fun c => decide (c = 0)) vacuous
  have lhs : upper (fun _ => 0) (fun _ => 0) 5 = none := by decide
  have rhs : scanWith (fun c => decide (c = 0)) 5 0 (5 - 4) = some 4 := by decide
  rw [lhs, rhs] at eq
  cases eq

/-- A loud sample at index `n` lies outside the prefix and changes nothing. -/
theorem sampleAtLengthIgnored :
    upper (fun i => if i = 5 then -32768 else 0) (fun _ => 0) 5 = none := by decide

/-- A loud last sample inside the prefix does change the result. -/
theorem lastSampleRead :
    upper (fun i => if i = 4 then 201 else 0) (fun _ => 0) 5 = some 4 := by decide

/-- One extra cursor step would form the window 3, 2, 1, 0, 0 by truncated
subtraction and report end 3, which `Correct` rejects. -/
theorem extraCursorRereadsZero :
    scan (fun i => if i = 0 then 101 else 0) (fun _ => 0) 5 0 2 = some 3 ∧
      upper (fun i => if i = 0 then 101 else 0) (fun _ => 0) 5 = none := by decide

theorem extraCursorIncorrect :
    ¬ Correct (fun i => if i = 0 then 101 else 0) (fun _ => 0) 5 (some 3) := by
  intro h
  obtain ⟨⟨lo, _, _⟩, _⟩ := h
  omega

/-! ## L6, L2, L3 · Short prefixes and the hypothesis `5 ≤ n` -/

/-- With four or fewer samples there is no complete window and no read. -/
theorem upper_short (l r : Channel) (n : Nat) (short : n ≤ 4) : upper l r n = none := by
  unfold upper
  cases h : n - 4 with
  | zero => rfl
  | succ k => omega

/-- `reverse_correct` without `5 ≤ n`. The hypothesis is redundant: for
`n ≤ 4` the scan returns `none` and no end is eligible. -/
theorem reverse_correct_any_length (l r : Channel) (n : Nat) :
    Correct l r n (upper l r n) := by
  by_cases long : 5 ≤ n
  · exact reverse_correct l r n long
  · rw [upper_short l r n (by omega)]
    intro e he
    obtain ⟨lo, hi, _⟩ := he
    omega

/-- The hypothesis is satisfiable and the conclusion is not vacuous: a
complete window can qualify, so `none` is refutable. -/
theorem reverse_correct_inhabited :
    Correct (fun _ => 0) (fun _ => 0) 5 (upper (fun _ => 0) (fun _ => 0) 5) :=
  reverse_correct _ _ 5 (by decide)

theorem noneRefuted : ¬ Correct (fun i => if i = 4 then 201 else 0) (fun _ => 0) 5 none := by
  intro h
  exact h 4 ⟨by decide, by decide, Or.inl (by decide)⟩

#print axioms mass_local
#print axioms rev_local
#print axioms upper_local
#print axioms eligible_local
#print axioms correct_local
#print axioms reverse_correct_local
#print axioms rev_at_or_beyond_last
#print axioms scan_eq_scanWith
#print axioms scanWith_cursors
#print axioms upper_cursors
#print axioms cursorBoundTight
#print axioms sampleAtLengthIgnored
#print axioms lastSampleRead
#print axioms extraCursorRereadsZero
#print axioms extraCursorIncorrect
#print axioms upper_short
#print axioms FirstSlice.Historical.Checks.reverse_correct_any_length
#print axioms reverse_correct_inhabited
#print axioms noneRefuted

end FirstSlice.Historical.Checks

namespace FirstSlice.PcmBounds.Checks

/-! ## L1 · The hazard removed by `autoImplicit false`

With Lean's defaults a misspelled type becomes a universally quantified
variable. The statement below quantifies over every type `Refrence`. -/

set_option relaxedAutoImplicit true in
set_option autoImplicit true in
theorem misspelledTypeIsBound : ∀ _ : Refrence, True := fun _ => trivial

example : ∀ α : Type, ∀ _ : α, True := fun α => @misspelledTypeIsBound α

/-! ## L2, L3 · `fiveMagnitudeSum_le` -/

/-- Five signed minima satisfy every hypothesis and attain the bound, which
fits in a signed 32-bit accumulator. -/
theorem fiveMagnitudeSum_le_inhabited :
    (-32768 ≤ (-32768 : Int) ∧ (-32768 : Int) ≤ 32767) ∧
      fiveMagnitudeSum (-32768) (-32768) (-32768) (-32768) (-32768) = 163840 ∧
      (163840 : Int) ≤ 2147483647 := by decide

/-- Each half of each hypothesis is needed. We drop one half for `a`. -/
theorem needs_a_upper :
    ¬ ∀ a b c d e : Int, -32768 ≤ a → (-32768 ≤ b ∧ b ≤ 32767) →
      (-32768 ≤ c ∧ c ≤ 32767) → (-32768 ≤ d ∧ d ≤ 32767) → (-32768 ≤ e ∧ e ≤ 32767) →
      fiveMagnitudeSum a b c d e ≤ 163840 := fun h =>
  absurd (h 32769 (-32768) (-32768) (-32768) (-32768)
    (by decide) (by decide) (by decide) (by decide) (by decide)) (by decide)

theorem needs_a_lower :
    ¬ ∀ a b c d e : Int, a ≤ 32767 → (-32768 ≤ b ∧ b ≤ 32767) →
      (-32768 ≤ c ∧ c ≤ 32767) → (-32768 ≤ d ∧ d ≤ 32767) → (-32768 ≤ e ∧ e ≤ 32767) →
      fiveMagnitudeSum a b c d e ≤ 163840 := fun h =>
  absurd (h (-32769) (-32768) (-32768) (-32768) (-32768)
    (by decide) (by decide) (by decide) (by decide) (by decide)) (by decide)

/-- Dropping the whole hypothesis at any other position also fails. -/
theorem needs_b :
    ¬ ∀ a b c d e : Int, (-32768 ≤ a ∧ a ≤ 32767) →
      (-32768 ≤ c ∧ c ≤ 32767) → (-32768 ≤ d ∧ d ≤ 32767) → (-32768 ≤ e ∧ e ≤ 32767) →
      fiveMagnitudeSum a b c d e ≤ 163840 := fun h =>
  absurd (h (-32768) 32769 (-32768) (-32768) (-32768)
    (by decide) (by decide) (by decide) (by decide)) (by decide)

theorem needs_c :
    ¬ ∀ a b c d e : Int, (-32768 ≤ a ∧ a ≤ 32767) → (-32768 ≤ b ∧ b ≤ 32767) →
      (-32768 ≤ d ∧ d ≤ 32767) → (-32768 ≤ e ∧ e ≤ 32767) →
      fiveMagnitudeSum a b c d e ≤ 163840 := fun h =>
  absurd (h (-32768) (-32768) 32769 (-32768) (-32768)
    (by decide) (by decide) (by decide) (by decide)) (by decide)

theorem needs_d :
    ¬ ∀ a b c d e : Int, (-32768 ≤ a ∧ a ≤ 32767) → (-32768 ≤ b ∧ b ≤ 32767) →
      (-32768 ≤ c ∧ c ≤ 32767) → (-32768 ≤ e ∧ e ≤ 32767) →
      fiveMagnitudeSum a b c d e ≤ 163840 := fun h =>
  absurd (h (-32768) (-32768) (-32768) (-32769) (-32768)
    (by decide) (by decide) (by decide) (by decide)) (by decide)

theorem needs_e :
    ¬ ∀ a b c d e : Int, (-32768 ≤ a ∧ a ≤ 32767) → (-32768 ≤ b ∧ b ≤ 32767) →
      (-32768 ≤ c ∧ c ≤ 32767) → (-32768 ≤ d ∧ d ≤ 32767) →
      fiveMagnitudeSum a b c d e ≤ 163840 := fun h =>
  absurd (h (-32768) (-32768) (-32768) (-32768) (-32769)
    (by decide) (by decide) (by decide) (by decide)) (by decide)

/-! ## L2 · Both sides of the `starts_head_*_iff` lemmas are satisfiable and refutable

The lemmas have no hypotheses. We check each right-hand side directly. -/

theorem firstWindow_holds : FirstWindow impulse 2 := by
  refine ⟨by decide, ?_⟩
  intro j hj
  rcases j with _ | _ | j
  · decide
  · decide
  · omega

theorem firstWindow_fails : ¬ FirstWindow impulse 3 := by
  intro h
  obtain ⟨_, earlier⟩ := h
  exact absurd (earlier 2 (by decide)) (by decide)

/-- No suffix of four or fewer samples qualifies, however loud. -/
theorem qualifies_short : ∀ r : Reference, r.length ≤ 4 → qualifies r = false
  | [], _ => rfl
  | [_], _ => rfl
  | [_, _], _ => rfl
  | [_, _, _], _ => rfl
  | [_, _, _, _], _ => rfl
  | _ :: _ :: _ :: _ :: _ :: _, h => by simp only [List.length_cons] at h <;> omega

theorem allMiss_holds :
    ∀ i, qualifies ((List.replicate 4 ((0, -32768) : Stereo)).drop i) = false := fun i =>
  qualifies_short _ (by rw [List.length_drop, List.length_replicate]; omega)

theorem allMiss_fails : ¬ ∀ i, qualifies (impulse.drop i) = false := fun h =>
  absurd (h 2) (by decide)

/-- L6. The forward model reports nothing for any reference of four or fewer samples. -/
theorem bounds_short (r : Reference) (short : r.length ≤ 4) : bounds r = none := by
  have hnone : (starts r).head? = none := (starts_head_none_iff r).2 fun i =>
    qualifies_short _ (by rw [List.length_drop]; omega)
  show endpoints (starts r) = none
  unfold endpoints
  rw [hnone] <;> rfl

/-! ## Shared helpers for both models -/

def sampleAt : Reference → Nat → Stereo
  | [], _ => (0, 0)
  | s :: _, 0 => s
  | _ :: rest, i + 1 => sampleAt rest i

def leftChannel (r : Reference) : Historical.Channel := fun i => (sampleAt r i).1
def rightChannel (r : Reference) : Historical.Channel := fun i => (sampleAt r i).2

/-! ## VF4 · Threshold table

Each row checks the forward `bounds` and the reverse `upper`. The rows
complement `thresholdEquality`, `rightChannelHit` and `impulseBounds`. -/

def thresholdTable : List (Reference × Option (Nat × Nat)) := [
  -- 199, 200 and 201 in the left channel, with mixed signs
  ([(40, 0), (-40, 0), (40, 0), (-40, 0), (39, 0)], none),
  ([(-40, 0), (40, 0), (-40, 0), (40, 0), (-40, 0)], none),
  ([(40, 0), (-40, 0), (40, 0), (-40, 0), (41, 0)], some (0, 4)),
  -- the same sums in the right channel
  ([(0, 39), (0, -40), (0, 40), (0, -40), (0, 40)], none),
  ([(0, 40), (0, -40), (0, 40), (0, -40), (0, 40)], none),
  ([(0, 40), (0, 40), (0, -41), (0, 40), (0, 40)], some (0, 4)),
  -- 199 in one channel does not combine with 101 in the other
  ([(40, 101), (40, 0), (40, 0), (40, 0), (39, 0)], none),
  -- five signed minima in either or both channels
  (List.replicate 5 (-32768, 0), some (0, 4)),
  (List.replicate 5 (0, -32768), some (0, 4)),
  (List.replicate 5 (-32768, -32768), some (0, 4)),
  -- 199 at the first window and 201 at the second
  ([(39, 0), (40, 0), (40, 0), (40, 0), (40, 0), (41, 0)], some (1, 5))
]

theorem thresholdTableHolds :
    thresholdTable.all (fun (r, expected) =>
      decide (bounds r = expected) &&
        decide (Historical.upper (leftChannel r) (rightChannel r) r.length =
          expected.map Prod.snd)) = true := by
  decide +kernel

/-! ## VF8 · Two-impulse onset grid

A left 201 at `i` and a right −201 at `j` in a reference of `len` samples.
An impulse at `p` qualifies the complete windows that start at
`p - 4` through `min p (len - 5)`. The publication rule takes the earliest
start and the latest end over both channels. -/

def impulses (len : Nat) (i j : Option Nat) : Reference :=
  (List.range len).map fun k =>
    ((if i = some k then 201 else 0 : Int16), (if j = some k then -201 else 0 : Int16))

def onsets (len : Nat) : List (Option Nat) := none :: (List.range len).map some

def single (len p : Nat) : Nat × Nat := (p - 4, min p (len - 5) + 4)

def earliestStart (len : Nat) : Option Nat → Option Nat → Option (Nat × Nat)
  | none, none => none
  | some p, none => some (single len p)
  | none, some q => some (single len q)
  | some p, some q =>
    some (min (single len p).1 (single len q).1, max (single len p).2 (single len q).2)

/-- A different stereo rule: the later of the two first starts. -/
def laterStart (len : Nat) : Option Nat → Option Nat → Option (Nat × Nat)
  | some p, some q =>
    some (max (single len p).1 (single len q).1, max (single len p).2 (single len q).2)
  | i, j => earliestStart len i j

/-- A different stereo rule: the earlier of the two last ends. -/
def earlierEnd (len : Nat) : Option Nat → Option Nat → Option (Nat × Nat)
  | some p, some q =>
    some (min (single len p).1 (single len q).1, min (single len p).2 (single len q).2)
  | i, j => earliestStart len i j

def gridColumnsAgree
    (boundsRule : Nat → Option Nat → Option Nat → Option (Nat × Nat))
    (upperRule : Nat → Option Nat → Option Nat → Option Nat)
    (len : Nat) : Bool :=
  (onsets len).all fun i => (onsets len).all fun j =>
    let r := impulses len i j
    decide (bounds r = boundsRule len i j) &&
      decide (Historical.upper (leftChannel r) (rightChannel r) len = upperRule len i j)

def gridAgrees (rule : Nat → Option Nat → Option Nat → Option (Nat × Nat)) (len : Nat) : Bool :=
  gridColumnsAgree rule (fun n i j => (rule n i j).map Prod.snd) len

theorem onsetGrid : [5, 6, 9].all (gridAgrees earliestStart) = true := by decide +kernel

/-- Perturbing only the start column fails while the end and reverse upper columns agree. -/
theorem onsetGridRejectsLaterStart : gridAgrees laterStart 9 = false := by decide +kernel

/-- Perturbing only the forward end column fails while the start and reverse upper columns agree. -/
theorem onsetGridRejectsEarlierEnd :
    gridColumnsAgree earlierEnd (fun n i j => (earliestStart n i j).map Prod.snd) 9 = false := by
  decide +kernel

/-- Perturbing only the reverse upper column fails while both forward bounds columns agree. -/
theorem onsetGridRejectsEarlierUpper :
    gridColumnsAgree earliestStart (fun n i j => (earlierEnd n i j).map Prod.snd) 9 = false := by
  decide +kernel

/-! ## L6 · Every short reference on a small alphabet

For lengths 0 through 4 we enumerate every reference over four stereo samples.
Both publication models report no activity, as `upper_short` and `bounds_short`
prove for every reference. `availablePrefixHit` is our Lean restatement of the
McGill short-file rule: it compares the sum of every available sample in one
channel with 200 and returns only whether the file is active. It matches
`mcgill_channel_start` in `formal/rust/src/lib.rs` and the expectations of
`short_and_mismatched_inputs` in `formal/rust/tests/reverse.rs` by reading; we
do not execute the Rust here. The difference between the two profiles is
intended, not a defect in either. -/

def shortAlphabet : List Stereo := [(0, 0), (41, 0), (0, -32768), (-32768, 201)]

def extendAll : List Reference → List Reference
  | [] => []
  | w :: ws => shortAlphabet.map (· :: w) ++ extendAll ws

def words : Nat → List Reference
  | 0 => [[]]
  | n + 1 => extendAll (words n)

def availablePrefixHit (r : Reference) : Bool :=
  decide (200 < (r.map fun s => magnitude s.1).foldl (· + ·) 0) ||
    decide (200 < (r.map fun s => magnitude s.2).foldl (· + ·) 0)

theorem shortReferencesInactive :
    [0, 1, 2, 3, 4].all (fun n => (words n).all fun r =>
      decide (bounds r = none) &&
        decide (Historical.upper (leftChannel r) (rightChannel r) n = none)) = true := by
  decide +kernel

/-- Counts of short references on which the McGill rule is active. -/
theorem shortMcGillActive :
    [0, 1, 2, 3, 4].map (fun n => ((words n).filter availablePrefixHit).length) =
      [0, 2, 12, 56, 240] := by
  decide +kernel

/-- One signed minimum: the Lean restatement of the McGill rule is active, and
both publication models report no activity. -/
theorem oneSampleProfiles :
    availablePrefixHit [(-32768, 0)] = true ∧ bounds [(-32768, 0)] = none ∧
      Historical.upper (leftChannel [(-32768, 0)]) (rightChannel [(-32768, 0)]) 1 = none := by
  decide

/-! ## PCM16 full-scale saturation and signed-minimum magnitude guard

Companion formal lemmas for the `verify2fmodel` slice of
`turian/verifyzimtohrli#366`: clamping scaled counts to `[-32768, 32767]`
prevents `+1.0 * 32768 = 32768` from wrapping to `-32768` in signed 16-bit
representation, while widening `-32768 : Int16` avoids two's-complement
signed-16-bit `abs(-32768)` wrap-around. -/

def saturatePcm16 (scaled : Int) : Int :=
  min 32767 (max (-32768) scaled)

theorem saturatePcm16_bounds (scaled : Int) :
    -32768 ≤ saturatePcm16 scaled ∧ saturatePcm16 scaled ≤ 32767 := by
  unfold saturatePcm16
  omega

/-- Clamping to `[-32768, 32767]` makes `Int16.ofInt` exact (zero wrap-around)
for every integer-scaled sample. -/
theorem saturatePcm16_roundtrip_int16 (scaled : Int) :
    (Int16.ofInt (saturatePcm16 scaled)).toInt = saturatePcm16 scaled := by
  have hb := saturatePcm16_bounds scaled
  rw [Int16.toInt_ofInt]
  change (saturatePcm16 scaled).bmod 65536 = saturatePcm16 scaled
  rw [Int.bmod_eq_of_le (by omega) (by omega)]

/-- Full-scale `+1.0` (`scaled = 32768`) saturates to `+32767` in `Int16`. -/
theorem saturatePcm16_pos_full_scale :
    saturatePcm16 32768 = 32767 ∧ (Int16.ofInt (saturatePcm16 32768)).toInt = 32767 := by
  decide

/-- Planted negative control: without clamping, `32768` wraps to `-32768` in `Int16`. -/
theorem unclamped_pos_full_scale_wraps : (Int16.ofInt 32768).toInt = -32768 := by
  decide

/-- Full-scale `-1.0` (`scaled = -32768`) maps exactly to `-32768` in `Int16`. -/
theorem saturatePcm16_neg_full_scale :
    saturatePcm16 (-32768) = -32768 ∧ (Int16.ofInt (saturatePcm16 (-32768))).toInt = -32768 := by
  decide

/-- Widened `magnitude (-32768 : Int16)` equals `32768` (strictly exceeding `i16::MAX`)
and activates the five-sample threshold without signed-16-bit overflow. -/
theorem signedMinimum_widened_magnitude_and_hit :
    magnitude (-32768 : Int16) = 32768 ∧ 32767 < magnitude (-32768 : Int16) ∧
      fiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = true := by
  decide

/-- Explicit signed 16-bit two's-complement wrapping `abs` directly in `Int16`:
negating a negative value wraps modulo `2^16`, so `-(-32768 : Int16) = -32768`. -/
def wrappingInt16Abs (x : Int16) : Int16 :=
  if x < 0 then -x else x

/-- In two's-complement signed 16-bit arithmetic, `wrappingInt16Abs (-32768)`
wraps back to `-32768`. -/
theorem wrappingInt16Abs_min :
    wrappingInt16Abs (-32768 : Int16) = (-32768 : Int16) ∧
      (wrappingInt16Abs (-32768 : Int16)).toInt = -32768 := by
  decide

/-- For every `Int16` other than `-32768`, `wrappingInt16Abs` is nonnegative. -/
theorem wrappingInt16Abs_nonneg_except_min (x : Int16) (hne : x ≠ -32768) :
    0 ≤ (wrappingInt16Abs x).toInt := by
  unfold wrappingInt16Abs
  have hlo : (-32768 : Int) ≤ x.toInt := x.le_toInt
  have hhi : x.toInt ≤ (32767 : Int) := x.toInt_le
  have hne_int : x.toInt ≠ -32768 := by
    intro h
    apply hne
    rw [← Int16.ofInt_toInt x, h]
    rfl
  split
  · rename_i hlt
    have hxlt : x.toInt < 0 := Int16.lt_iff_toInt_lt.mp hlt
    rw [Int16.toInt_neg]
    change (-x.toInt).bmod 65536 ≥ 0
    rw [Int.bmod_eq_of_le (by omega) (by omega)]
    omega
  · rename_i hge
    have hxge : 0 ≤ x.toInt := by
      have : ¬ (x.toInt < 0) := fun h => hge (Int16.lt_iff_toInt_lt.mpr h)
      omega
    exact hxge

def wrappingFiveSampleSum (a b c d e : Int16) : Int :=
  (wrappingInt16Abs a).toInt + (wrappingInt16Abs b).toInt + (wrappingInt16Abs c).toInt +
    (wrappingInt16Abs d).toInt + (wrappingInt16Abs e).toInt

def wrappingFiveSampleHit (a b c d e : Int16) : Bool :=
  decide (200 < wrappingFiveSampleSum a b c d e)

/-- Planted negative control: summing five `wrappingInt16Abs (-32768)` values
yields `-163840 ≤ 200` and falsely reports silence, whereas widened
`fiveSampleHit` reports active (`true`). -/
theorem wrapping_i16_abs_of_min_fails_activity :
    wrappingFiveSampleSum (-32768) (-32768) (-32768) (-32768) (-32768) = -163840 ∧
      wrappingFiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = false ∧
      fiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = true := by
  decide

#print axioms misspelledTypeIsBound
#print axioms fiveMagnitudeSum_le_inhabited
#print axioms needs_a_upper
#print axioms needs_a_lower
#print axioms needs_b
#print axioms needs_c
#print axioms needs_d
#print axioms needs_e
#print axioms firstWindow_holds
#print axioms firstWindow_fails
#print axioms qualifies_short
#print axioms allMiss_holds
#print axioms allMiss_fails
#print axioms bounds_short
#print axioms oneSampleProfiles
#print axioms thresholdTableHolds
#print axioms onsetGrid
#print axioms onsetGridRejectsLaterStart
#print axioms onsetGridRejectsEarlierEnd
#print axioms onsetGridRejectsEarlierUpper
#print axioms shortReferencesInactive
#print axioms shortMcGillActive
#print axioms saturatePcm16_bounds
#print axioms saturatePcm16_roundtrip_int16
#print axioms saturatePcm16_pos_full_scale
#print axioms unclamped_pos_full_scale_wraps
#print axioms saturatePcm16_neg_full_scale
#print axioms signedMinimum_widened_magnitude_and_hit
#print axioms wrappingInt16Abs_min
#print axioms wrappingInt16Abs_nonneg_except_min
#print axioms wrapping_i16_abs_of_min_fails_activity

end FirstSlice.PcmBounds.Checks
