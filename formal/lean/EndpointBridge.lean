import Std
import PcmBounds
import ReverseEndpoint

/-!
We connect the list-based publication model in `PcmBounds.lean` with the
function-based reverse scan in `ReverseEndpoint.lean`. We characterize the
last qualifying window (`starts_getLast_some_iff`, `starts_getLast_none_iff`),
the full `bounds` pair (`bounds_some_iff`, `bounds_none_iff`), interval
validity (`lo + 4 ≤ hi ∧ hi < r.length`), and prove that the upper endpoint
from `PcmBounds` equals `Historical.upper` for every reference of any length.
-/
namespace FirstSlice.EndpointBridge

/-- Total sample view of a finite stereo reference, padded with silence past its length. -/
def sampleAt : PcmBounds.Reference → Nat → PcmBounds.Stereo
  | [], _ => (0, 0)
  | s :: _, 0 => s
  | _ :: rest, i + 1 => sampleAt rest i

def leftChannel (r : PcmBounds.Reference) : Historical.Channel := fun i => (sampleAt r i).1
def rightChannel (r : PcmBounds.Reference) : Historical.Channel := fun i => (sampleAt r i).2

/-- The window at `i` qualifies, and every later window in the reference fails. -/
def LastWindow (r : PcmBounds.Reference) (i : Nat) : Prop :=
  PcmBounds.qualifies (r.drop i) = true ∧ ∀ j, i < j → PcmBounds.qualifies (r.drop j) = false

private theorem sampleAt_drop (r : PcmBounds.Reference) (i k : Nat) :
    sampleAt (r.drop i) k = sampleAt r (i + k) := by
  induction r generalizing i with
  | nil =>
    cases i <;> rfl
  | cons _ rest ih =>
    cases i with
    | zero =>
      rw [show 0 + k = k by omega]
      rfl
    | succ i =>
      rw [show i + 1 + k = (i + k) + 1 by omega]
      exact ih i

private theorem qualifies_iff_five_and_mass : ∀ suffix : PcmBounds.Reference,
    PcmBounds.qualifies suffix = true ↔
      5 ≤ suffix.length ∧
        (200 < Historical.mass (leftChannel suffix) 0 ∨
          200 < Historical.mass (rightChannel suffix) 0)
  | [] =>
    ⟨fun h => (by cases h), fun ⟨h, _⟩ => by simp only [List.length_nil] at h; omega⟩
  | [_] =>
    ⟨fun h => (by cases h), fun ⟨h, _⟩ => by simp only [List.length_cons, List.length_nil] at h; omega⟩
  | [_, _] =>
    ⟨fun h => (by cases h), fun ⟨h, _⟩ => by simp only [List.length_cons, List.length_nil] at h; omega⟩
  | [_, _, _] =>
    ⟨fun h => (by cases h), fun ⟨h, _⟩ => by simp only [List.length_cons, List.length_nil] at h; omega⟩
  | [_, _, _, _] =>
    ⟨fun h => (by cases h), fun ⟨h, _⟩ => by simp only [List.length_cons, List.length_nil] at h; omega⟩
  | a :: b :: c :: d :: e :: rest => by
    have hlen : 5 ≤ (a :: b :: c :: d :: e :: rest).length := by
      simp only [List.length_cons]
      omega
    have hq : PcmBounds.qualifies (a :: b :: c :: d :: e :: rest) = true ↔
        200 < Historical.mass (leftChannel (a :: b :: c :: d :: e :: rest)) 0 ∨
          200 < Historical.mass (rightChannel (a :: b :: c :: d :: e :: rest)) 0 := by
      change (decide (200 < Historical.mass (leftChannel (a :: b :: c :: d :: e :: rest)) 0) ||
        decide (200 < Historical.mass (rightChannel (a :: b :: c :: d :: e :: rest)) 0)) = true ↔ _
      rw [Bool.or_eq_true, decide_eq_true_eq, decide_eq_true_eq]
    exact ⟨fun h => ⟨hlen, hq.mp h⟩, fun ⟨_, h⟩ => hq.mpr h⟩

private theorem mass_left_drop (r : PcmBounds.Reference) (i : Nat) :
    Historical.mass (leftChannel (r.drop i)) 0 = Historical.mass (leftChannel r) i := by
  unfold Historical.mass leftChannel
  simp only [sampleAt_drop, Nat.add_zero, Nat.zero_add]

private theorem mass_right_drop (r : PcmBounds.Reference) (i : Nat) :
    Historical.mass (rightChannel (r.drop i)) 0 = Historical.mass (rightChannel r) i := by
  unfold Historical.mass rightChannel
  simp only [sampleAt_drop, Nat.add_zero, Nat.zero_add]

/-- A suffix at `i` qualifies in `PcmBounds` exactly when `i + 4` is eligible in `Historical`. -/
theorem qualifies_drop_iff_eligible (r : PcmBounds.Reference) (i : Nat) :
    PcmBounds.qualifies (r.drop i) = true ↔
      Historical.Eligible (leftChannel r) (rightChannel r) r.length (i + 4) := by
  rw [qualifies_iff_five_and_mass, List.length_drop, mass_left_drop, mass_right_drop]
  unfold Historical.Eligible
  rw [show i + 4 - 4 = i by omega]
  constructor
  · rintro ⟨hlen, hmass⟩
    exact ⟨by omega, by omega, hmass⟩
  · rintro ⟨_, hlt, hmass⟩
    exact ⟨by omega, hmass⟩

/-- An inclusive end `e` is eligible in `Historical` exactly when `4 ≤ e` and
the window starting at `e - 4` qualifies in `PcmBounds`. -/
theorem eligible_iff_qualifies_drop (r : PcmBounds.Reference) (e : Nat) :
    Historical.Eligible (leftChannel r) (rightChannel r) r.length e ↔
      4 ≤ e ∧ PcmBounds.qualifies (r.drop (e - 4)) = true := by
  constructor
  · intro he
    have lo : 4 ≤ e := he.1
    have he' : Historical.Eligible (leftChannel r) (rightChannel r) r.length (e - 4 + 4) := by
      rwa [show e - 4 + 4 = e by omega]
    exact ⟨lo, (qualifies_drop_iff_eligible r (e - 4)).mpr he'⟩
  · rintro ⟨lo, hq⟩
    have he := (qualifies_drop_iff_eligible r (e - 4)).mp hq
    rwa [show e - 4 + 4 = e by omega] at he

private theorem getLast?_cons_cons {α : Type} (x y : α) (ys : List α) :
    (x :: y :: ys).getLast? = (y :: ys).getLast? := rfl

private theorem getLast?_eq_none_iff {α : Type} (xs : List α) :
    xs.getLast? = none ↔ xs = [] := by
  cases xs with
  | nil => exact ⟨fun _ => rfl, fun _ => rfl⟩
  | cons x xs =>
    induction xs generalizing x with
    | nil => exact ⟨fun h => (by cases h), fun h => (by cases h)⟩
    | cons y ys ih =>
      rw [getLast?_cons_cons]
      exact ⟨fun h => (by cases (ih y).mp h), fun h => (by cases h)⟩

private theorem getLast?_none_iff_head?_none {α : Type} (xs : List α) :
    xs.getLast? = none ↔ xs.head? = none := by
  cases xs with
  | nil => exact ⟨fun _ => rfl, fun _ => rfl⟩
  | cons x xs =>
    exact ⟨fun h => (by cases (getLast?_eq_none_iff (x :: xs)).mp h), fun h => (by cases h)⟩

private theorem getLast?_cons_of_none {α : Type} (x : α) (xs : List α)
    (h : xs.getLast? = none) : (x :: xs).getLast? = some x := by
  have hnil := (getLast?_eq_none_iff xs).mp h
  subst hnil
  rfl

private theorem getLast?_cons_of_some {α : Type} (x y : α) (xs : List α)
    (h : xs.getLast? = some y) : (x :: xs).getLast? = some y := by
  cases xs with
  | nil => cases h
  | cons z zs =>
    rw [getLast?_cons_cons]
    exact h

private theorem lastWindow_zero (r : PcmBounds.Reference) :
    LastWindow r 0 ↔
      PcmBounds.qualifies r = true ∧ ∀ j, PcmBounds.qualifies (r.drop (j + 1)) = false := by
  unfold LastWindow
  constructor
  · rintro ⟨hit, later⟩
    exact ⟨hit, fun j => later (j + 1) (Nat.zero_lt_succ j)⟩
  · rintro ⟨hit, later⟩
    refine ⟨hit, ?_⟩
    intro j hj
    cases j with
    | zero => omega
    | succ j => exact later j

private theorem lastWindow_succ (x : PcmBounds.Stereo) (xs : PcmBounds.Reference) (i : Nat) :
    LastWindow (x :: xs) (i + 1) ↔ LastWindow xs i := by
  unfold LastWindow
  constructor
  · rintro ⟨hit, later⟩
    exact ⟨hit, fun j hj => later (j + 1) (Nat.succ_lt_succ hj)⟩
  · rintro ⟨hit, later⟩
    refine ⟨hit, ?_⟩
    intro j hj
    cases j with
    | zero => omega
    | succ j => exact later j (Nat.lt_of_succ_lt_succ hj)

private theorem scan_getLast_none (r : PcmBounds.Reference) (base : Nat) :
    (PcmBounds.scan base r).getLast? = none ↔ ∀ i, PcmBounds.qualifies (r.drop i) = false := by
  rw [getLast?_none_iff_head?_none]
  induction r generalizing base with
  | nil =>
    simp [PcmBounds.scan, PcmBounds.qualifies, PcmBounds.channelHit]
  | cons x xs ih =>
    cases h : PcmBounds.qualifies (x :: xs) with
    | false =>
      have step : (PcmBounds.scan base (x :: xs)).head? =
          (PcmBounds.scan (base + 1) xs).head? := by
        simp [PcmBounds.scan, h]
      rw [step, ih (base + 1)]
      constructor
      · intro all i
        cases i with
        | zero => exact h
        | succ i => exact all i
      · intro all i
        exact all (i + 1)
    | true =>
      have step : (PcmBounds.scan base (x :: xs)).head? = some base := by
        simp [PcmBounds.scan, h]
      rw [step]
      constructor
      · intro hnone
        cases hnone
      · intro all
        have := all 0
        simp [h] at this

private theorem scan_getLast_lower (r : PcmBounds.Reference) (base k : Nat)
    (found : (PcmBounds.scan base r).getLast? = some k) : base ≤ k := by
  induction r generalizing base with
  | nil => simp [PcmBounds.scan] at found
  | cons x xs ih =>
    cases h : PcmBounds.qualifies (x :: xs) with
    | false =>
      have next : (PcmBounds.scan (base + 1) xs).getLast? = some k := by
        simpa [PcmBounds.scan, h] using found
      exact Nat.le_trans (Nat.le_succ base) (ih (base + 1) next)
    | true =>
      have eqCons : PcmBounds.scan base (x :: xs) = base :: PcmBounds.scan (base + 1) xs := by
        simp [PcmBounds.scan, h]
      rw [eqCons] at found
      cases hrest : (PcmBounds.scan (base + 1) xs).getLast? with
      | none =>
        rw [getLast?_cons_of_none base _ hrest] at found
        have eqn : base = k := Option.some.inj found
        omega
      | some m =>
        rw [getLast?_cons_of_some base m _ hrest] at found
        have eqn : m = k := Option.some.inj found
        subst eqn
        have lower := ih (base + 1) hrest
        omega

private theorem scan_getLast_lastWindow (r : PcmBounds.Reference) (base i : Nat) :
    (PcmBounds.scan base r).getLast? = some (base + i) ↔ LastWindow r i := by
  induction r generalizing base i with
  | nil =>
    simp [PcmBounds.scan, LastWindow, PcmBounds.qualifies, PcmBounds.channelHit]
  | cons x xs ih =>
    cases h : PcmBounds.qualifies (x :: xs) with
    | false =>
      have step : (PcmBounds.scan base (x :: xs)).getLast? =
          (PcmBounds.scan (base + 1) xs).getLast? := by
        simp [PcmBounds.scan, h]
      cases i with
      | zero =>
        rw [step, lastWindow_zero]
        constructor
        · intro found
          have lower := scan_getLast_lower xs (base + 1) base (by rwa [Nat.add_zero] at found)
          omega
        · rintro ⟨hit, _⟩
          simp [h] at hit
      | succ i =>
        rw [step, show base + (i + 1) = (base + 1) + i by omega, ih (base + 1) i, lastWindow_succ]
    | true =>
      have eqCons : PcmBounds.scan base (x :: xs) = base :: PcmBounds.scan (base + 1) xs := by
        simp [PcmBounds.scan, h]
      rw [eqCons]
      cases i with
      | zero =>
        rw [lastWindow_zero, Nat.add_zero]
        cases hrest : (PcmBounds.scan (base + 1) xs).getLast? with
        | none =>
          rw [getLast?_cons_of_none base _ hrest]
          have allMiss := (scan_getLast_none xs (base + 1)).mp hrest
          exact ⟨fun _ => ⟨h, fun j => allMiss j⟩, fun _ => rfl⟩
        | some m =>
          rw [getLast?_cons_of_some base m _ hrest]
          constructor
          · intro eq
            have lower := scan_getLast_lower xs (base + 1) m hrest
            have : m = base := Option.some.inj eq
            omega
          · rintro ⟨_, later⟩
            have hnone := (scan_getLast_none xs (base + 1)).mpr (fun j => later j)
            rw [hnone] at hrest
            cases hrest
      | succ i =>
        rw [lastWindow_succ, show base + (i + 1) = (base + 1) + i by omega]
        cases hrest : (PcmBounds.scan (base + 1) xs).getLast? with
        | none =>
          rw [getLast?_cons_of_none base _ hrest]
          have allMiss := (scan_getLast_none xs (base + 1)).mp hrest
          constructor
          · intro eq
            have : base = base + 1 + i := Option.some.inj eq
            omega
          · rintro ⟨hit, _⟩
            have := allMiss i
            simp [hit] at this
        | some m =>
          rw [getLast?_cons_of_some base m _ hrest]
          rw [← ih (base + 1) i, hrest]

/-- The last result characterizes the latest qualifying complete window on any finite reference. -/
theorem starts_getLast_some_iff (r : PcmBounds.Reference) (i : Nat) :
    (PcmBounds.starts r).getLast? = some i ↔ LastWindow r i := by
  simpa [PcmBounds.starts] using scan_getLast_lastWindow r 0 i

/-- The last qualifying window is absent exactly when no complete window qualifies. -/
theorem starts_getLast_none_iff (r : PcmBounds.Reference) :
    (PcmBounds.starts r).getLast? = none ↔ ∀ i, PcmBounds.qualifies (r.drop i) = false :=
  scan_getLast_none r 0

private theorem endpoints_cons_eq (x y : Nat) (xs : List Nat)
    (hlast : (x :: xs).getLast? = some y) :
    PcmBounds.endpoints (x :: xs) = some (x, y + 4) := by
  unfold PcmBounds.endpoints
  rw [hlast]
  rfl

private theorem endpoints_map_snd (hits : List Nat) :
    (PcmBounds.endpoints hits).map Prod.snd = hits.getLast?.map (· + 4) := by
  cases hits with
  | nil => rfl
  | cons x xs =>
    cases hlast : (x :: xs).getLast? with
    | none => cases (getLast?_eq_none_iff (x :: xs)).mp hlast
    | some y =>
      rw [endpoints_cons_eq x y xs hlast]
      rfl

/-- `bounds r` is `none` exactly when no complete window qualifies on either channel. -/
theorem bounds_none_iff (r : PcmBounds.Reference) :
    PcmBounds.bounds r = none ↔ ∀ i, PcmBounds.qualifies (r.drop i) = false := by
  rw [← PcmBounds.starts_head_none_iff r]
  unfold PcmBounds.bounds
  cases PcmBounds.starts r with
  | nil => exact ⟨fun _ => rfl, fun _ => rfl⟩
  | cons x xs =>
    cases hlast : (x :: xs).getLast? with
    | none => cases (getLast?_eq_none_iff (x :: xs)).mp hlast
    | some y =>
      rw [endpoints_cons_eq x y xs hlast]
      exact ⟨fun h => (by cases h), fun h => (by cases h)⟩

/-- `bounds r` returns `some (lo, hi)` exactly when `lo` is the earliest qualifying window
start and `hi = j + 4` where `j` is the latest qualifying window start. -/
theorem bounds_some_iff (r : PcmBounds.Reference) (lo hi : Nat) :
    PcmBounds.bounds r = some (lo, hi) ↔
      ∃ j, PcmBounds.FirstWindow r lo ∧ LastWindow r j ∧ hi = j + 4 := by
  constructor
  · intro hb
    unfold PcmBounds.bounds at hb
    cases hs : PcmBounds.starts r with
    | nil =>
      rw [hs] at hb
      cases hb
    | cons x xs =>
      rw [hs] at hb
      cases hlast : (x :: xs).getLast? with
      | none => cases (getLast?_eq_none_iff (x :: xs)).mp hlast
      | some y =>
        rw [endpoints_cons_eq x y xs hlast] at hb
        have hpair := Option.some.inj hb
        have hlo : x = lo := congrArg Prod.fst hpair
        have hhi : y + 4 = hi := congrArg Prod.snd hpair
        have hfirst : PcmBounds.FirstWindow r lo := by
          apply (PcmBounds.starts_head_some_iff r lo).mp
          rw [hs, hlo]
          rfl
        have hlastw : LastWindow r y := by
          apply (starts_getLast_some_iff r y).mp
          rw [hs]
          exact hlast
        exact ⟨y, hfirst, hlastw, hhi.symm⟩
  · rintro ⟨j, hfirst, hlastw, rfl⟩
    have hhead : (PcmBounds.starts r).head? = some lo :=
      (PcmBounds.starts_head_some_iff r lo).mpr hfirst
    have hlast : (PcmBounds.starts r).getLast? = some j :=
      (starts_getLast_some_iff r j).mpr hlastw
    unfold PcmBounds.bounds
    cases hs : PcmBounds.starts r with
    | nil =>
      rw [hs] at hhead
      cases hhead
    | cons x xs =>
      rw [hs] at hhead hlast
      have hlo : x = lo := Option.some.inj hhead
      subst hlo
      exact endpoints_cons_eq x j xs hlast

/-- Any active interval returned by `bounds` spans at least one complete five-sample
window inside `[0, r.length)`. -/
theorem bounds_valid_interval (r : PcmBounds.Reference) (lo hi : Nat)
    (hb : PcmBounds.bounds r = some (lo, hi)) :
    lo + 4 ≤ hi ∧ hi < r.length := by
  obtain ⟨j, hfirst, hlastw, rfl⟩ := (bounds_some_iff r lo hi).mp hb
  have hle : lo ≤ j := by
    by_cases h : lo ≤ j
    · exact h
    · have hfalse := hfirst.2 j (by omega)
      have htrue := hlastw.1
      rw [htrue] at hfalse
      cases hfalse
  have helig := (qualifies_drop_iff_eligible r j).mp hlastw.1
  exact ⟨by omega, helig.2.1⟩

/-- `Historical.Correct` determines the upper endpoint uniquely. -/
theorem correct_unique (l r : Historical.Channel) (n : Nat) (a b : Option Nat)
    (ha : Historical.Correct l r n a) (hb : Historical.Correct l r n b) :
    a = b := by
  cases a with
  | none =>
    cases b with
    | none => rfl
    | some v => exact absurd hb.1 (ha v)
  | some u =>
    cases b with
    | none => exact absurd ha.1 (hb u)
    | some v =>
      have h1 : u ≤ v := hb.2 u ha.1
      have h2 : v ≤ u := ha.2 v hb.1
      exact congrArg some (Nat.le_antisymm h1 h2)

/-- The list-based upper endpoint `(starts r).getLast?.map (· + 4)` satisfies
`Historical.Correct` on the channel view of `r`. -/
theorem starts_getLast_correct (r : PcmBounds.Reference) :
    Historical.Correct (leftChannel r) (rightChannel r) r.length
      ((PcmBounds.starts r).getLast?.map (· + 4)) := by
  cases hlast : (PcmBounds.starts r).getLast? with
  | none =>
    have allMiss := (starts_getLast_none_iff r).mp hlast
    intro e he
    obtain ⟨_, hq⟩ := (eligible_iff_qualifies_drop r e).mp he
    have hfalse := allMiss (e - 4)
    rw [hq] at hfalse
    cases hfalse
  | some i =>
    obtain ⟨hit, later⟩ := (starts_getLast_some_iff r i).mp hlast
    refine ⟨(qualifies_drop_iff_eligible r i).mp hit, ?_⟩
    intro e he
    obtain ⟨lo, hq⟩ := (eligible_iff_qualifies_drop r e).mp he
    by_cases hle : e ≤ i + 4
    · exact hle
    · have hfalse := later (e - 4) (by omega)
      rw [hq] at hfalse
      cases hfalse

/-- Bridge theorem: the list-based upper endpoint from `PcmBounds.starts` agrees with
the function-based reverse scan `Historical.upper` for every reference of any length. -/
theorem starts_getLast_add_four_eq_upper (r : PcmBounds.Reference) :
    (PcmBounds.starts r).getLast?.map (· + 4) =
      Historical.upper (leftChannel r) (rightChannel r) r.length :=
  correct_unique (leftChannel r) (rightChannel r) r.length _ _
    (starts_getLast_correct r)
    (Historical.reverse_correct_any_length (leftChannel r) (rightChannel r) r.length)

/-- Bridge theorem: the upper coordinate of `PcmBounds.bounds` agrees with
`Historical.upper` for every reference of any length. -/
theorem bounds_snd_eq_upper (r : PcmBounds.Reference) :
    (PcmBounds.bounds r).map Prod.snd =
      Historical.upper (leftChannel r) (rightChannel r) r.length := by
  unfold PcmBounds.bounds
  rw [endpoints_map_snd, starts_getLast_add_four_eq_upper]

/-- Bridge theorem for arbitrary channel functions agreeing with `ref` on `[0, ref.length)`. -/
theorem bounds_snd_eq_upper_of_agree (ref : PcmBounds.Reference) (l r : Historical.Channel)
    (hl : ∀ j, j < ref.length → l j = (sampleAt ref j).1)
    (hr : ∀ j, j < ref.length → r j = (sampleAt ref j).2) :
    (PcmBounds.bounds ref).map Prod.snd = Historical.upper l r ref.length := by
  unfold PcmBounds.bounds
  rw [endpoints_map_snd, starts_getLast_add_four_eq_upper]
  apply correct_unique (leftChannel ref) (rightChannel ref) ref.length
  · exact Historical.reverse_correct_any_length (leftChannel ref) (rightChannel ref) ref.length
  · have helig (e : Nat) :
        Historical.Eligible l r ref.length e ↔
          Historical.Eligible (leftChannel ref) (rightChannel ref) ref.length e := by
      unfold Historical.Eligible Historical.mass leftChannel rightChannel
      constructor
      · rintro ⟨lo, hi, hmass⟩
        rw [hl (e - 4) (by omega), hl (e - 4 + 1) (by omega), hl (e - 4 + 2) (by omega),
          hl (e - 4 + 3) (by omega), hl (e - 4 + 4) (by omega),
          hr (e - 4) (by omega), hr (e - 4 + 1) (by omega), hr (e - 4 + 2) (by omega),
          hr (e - 4 + 3) (by omega), hr (e - 4 + 4) (by omega)] at hmass
        exact ⟨lo, hi, hmass⟩
      · rintro ⟨lo, hi, hmass⟩
        rw [← hl (e - 4) (by omega), ← hl (e - 4 + 1) (by omega), ← hl (e - 4 + 2) (by omega),
          ← hl (e - 4 + 3) (by omega), ← hl (e - 4 + 4) (by omega),
          ← hr (e - 4) (by omega), ← hr (e - 4 + 1) (by omega), ← hr (e - 4 + 2) (by omega),
          ← hr (e - 4 + 3) (by omega), ← hr (e - 4 + 4) (by omega)] at hmass
        exact ⟨lo, hi, hmass⟩
    have hcorr := Historical.reverse_correct_any_length l r ref.length
    cases hu : Historical.upper l r ref.length with
    | none =>
      rw [hu] at hcorr
      intro e he
      exact hcorr e ((helig e).mpr he)
    | some u =>
      rw [hu] at hcorr
      exact ⟨(helig u).mp hcorr.1, fun e he => hcorr.2 e ((helig e).mpr he)⟩

#print axioms qualifies_drop_iff_eligible
#print axioms eligible_iff_qualifies_drop
#print axioms starts_getLast_some_iff
#print axioms starts_getLast_none_iff
#print axioms bounds_none_iff
#print axioms bounds_some_iff
#print axioms bounds_valid_interval
#print axioms correct_unique
#print axioms starts_getLast_correct
#print axioms starts_getLast_add_four_eq_upper
#print axioms bounds_snd_eq_upper
#print axioms bounds_snd_eq_upper_of_agree

end FirstSlice.EndpointBridge
