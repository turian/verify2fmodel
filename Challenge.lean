import Std

-- Frozen without importing the model modules. Every public definition and theorem
-- statement below is checked against `Model` by Lean Comparator.
namespace FirstSlice.PcmBounds

abbrev Stereo := Int16 × Int16
abbrev Reference := List Stereo

def magnitude (x : Int16) : Nat := x.toInt.natAbs

def fiveMagnitudeSum (a b c d e : Int) : Nat :=
  a.natAbs + b.natAbs + c.natAbs + d.natAbs + e.natAbs

def fiveSampleHit (a b c d e : Int) : Bool :=
  decide (200 < fiveMagnitudeSum a b c d e)

theorem fiveMagnitudeSum_le (a b c d e : Int)
    (ha : -32768 ≤ a ∧ a ≤ 32767) (hb : -32768 ≤ b ∧ b ≤ 32767)
    (hc : -32768 ≤ c ∧ c ≤ 32767) (hd : -32768 ≤ d ∧ d ≤ 32767)
    (he : -32768 ≤ e ∧ e ≤ 32767) :
    fiveMagnitudeSum a b c d e ≤ 163840 := by
  have bound (x : Int) (h : -32768 ≤ x ∧ x ≤ 32767) : x.natAbs ≤ 32768 := by
    cases x <;> simp_all [Int.natAbs] <;> omega
  unfold fiveMagnitudeSum
  have := bound a ha
  have := bound b hb
  have := bound c hc
  have := bound d hd
  have := bound e he
  omega

def channelHit (ch : Stereo → Int16) : Reference → Bool
  | a :: b :: c :: d :: e :: _ =>
    fiveSampleHit (ch a).toInt (ch b).toInt (ch c).toInt (ch d).toInt (ch e).toInt
  | _ => false

def qualifies (suffix : Reference) : Bool :=
  channelHit Prod.fst suffix || channelHit Prod.snd suffix

def scan (index : Nat) : Reference → List Nat
  | [] => []
  | sample :: tail =>
    let rest := scan (index + 1) tail
    if qualifies (sample :: tail) then index :: rest else rest

def starts (r : Reference) : List Nat := scan 0 r

def endpoints (hits : List Nat) : Option (Nat × Nat) := do
  let first ← hits.head?
  let last ← hits.getLast?
  return (first, last + 4)

def bounds (r : Reference) : Option (Nat × Nat) := endpoints (starts r)

def exchange (s : Stereo) : Stereo := (s.2, s.1)

theorem channelHit_exchange (ch : Stereo → Int16) : ∀ suffix : Reference,
    channelHit ch (suffix.map exchange) = channelHit (fun s => ch (exchange s)) suffix
  | [] => rfl
  | [_] => rfl
  | [_, _] => rfl
  | [_, _, _] => rfl
  | [_, _, _, _] => rfl
  | _ :: _ :: _ :: _ :: _ :: _ => rfl

theorem qualifies_exchange (suffix : Reference) :
    qualifies (suffix.map exchange) = qualifies suffix := by
  unfold qualifies
  simp only [channelHit_exchange]
  exact Bool.or_comm _ _

theorem scan_exchange (r : Reference) (index : Nat) :
    scan index (r.map exchange) = scan index r := by
  induction r generalizing index with
  | nil => rfl
  | cons sample tail ih =>
    change (if qualifies ((sample :: tail).map exchange) then
              index :: scan (index + 1) (tail.map exchange)
            else scan (index + 1) (tail.map exchange)) =
           (if qualifies (sample :: tail) then index :: scan (index + 1) tail
            else scan (index + 1) tail)
    rw [qualifies_exchange, ih]

theorem starts_exchange (r : Reference) : starts (r.map exchange) = starts r :=
  scan_exchange r 0

theorem bounds_exchange (r : Reference) : bounds (r.map exchange) = bounds r :=
  congrArg endpoints (starts_exchange r)

def FirstWindow (r : Reference) (i : Nat) : Prop :=
  qualifies (r.drop i) = true ∧ ∀ j, j < i → qualifies (r.drop j) = false

private theorem firstWindow_zero (r : Reference) :
    FirstWindow r 0 ↔ qualifies r = true := by
  simp [FirstWindow]

private theorem firstWindow_succ (x : Stereo) (xs : Reference) (i : Nat) :
    FirstWindow (x :: xs) (i + 1) ↔
      qualifies (x :: xs) = false ∧ FirstWindow xs i := by
  constructor
  · rintro ⟨hit, earlier⟩
    exact ⟨earlier 0 (Nat.zero_lt_succ i), hit,
      fun j hj => earlier (j + 1) (Nat.succ_lt_succ hj)⟩
  · rintro ⟨skip, hit, earlier⟩
    refine ⟨hit, ?_⟩
    intro j hj
    cases j with
    | zero => exact skip
    | succ j => exact earlier j (Nat.lt_of_succ_lt_succ hj)

private theorem scan_head_lower (r : Reference) (base k : Nat)
    (found : (scan base r).head? = some k) : base ≤ k := by
  induction r generalizing base with
  | nil => simp [scan] at found
  | cons x xs ih =>
    cases h : qualifies (x :: xs) with
    | false =>
      have next : (scan (base + 1) xs).head? = some k := by
        simpa [scan, h] using found
      exact Nat.le_trans (Nat.le_succ base) (ih (base + 1) next)
    | true =>
      have eqn : base = k := by simpa [scan, h] using found
      omega

private theorem scan_head_firstWindow (r : Reference) (base i : Nat) :
    (scan base r).head? = some (base + i) ↔ FirstWindow r i := by
  induction r generalizing base i with
  | nil => simp [scan, FirstWindow, qualifies, channelHit]
  | cons x xs ih =>
    cases h : qualifies (x :: xs) with
    | false =>
      cases i with
      | zero =>
        rw [firstWindow_zero]
        constructor
        · intro found
          have next : (scan (base + 1) xs).head? = some base := by
            simpa [scan, h] using found
          have lower := scan_head_lower xs (base + 1) base next
          omega
        · intro hit
          simp [h] at hit
      | succ i =>
        have step : (scan base (x :: xs)).head? = (scan (base + 1) xs).head? := by
          simp [scan, h]
        have shift : base + (i + 1) = (base + 1) + i := by omega
        rw [step, shift, ih, firstWindow_succ]
        simp [h]
    | true =>
      cases i with
      | zero => simp [scan, h, firstWindow_zero]
      | succ i =>
        rw [firstWindow_succ]
        constructor
        · intro found
          simp [scan, h] at found
        · rintro ⟨skip, _⟩
          simp [h] at skip

theorem starts_head_some_iff (r : Reference) (i : Nat) :
    (starts r).head? = some i ↔ FirstWindow r i := by
  simpa [starts] using scan_head_firstWindow r 0 i

private theorem all_miss_cons (x : Stereo) (xs : Reference) :
    (∀ i, qualifies ((x :: xs).drop i) = false) ↔
      qualifies (x :: xs) = false ∧ ∀ i, qualifies (xs.drop i) = false := by
  constructor
  · intro misses
    exact ⟨misses 0, fun i => misses (i + 1)⟩
  · rintro ⟨skip, misses⟩ i
    cases i with
    | zero => exact skip
    | succ i => exact misses i

private theorem scan_head_none (r : Reference) (base : Nat) :
    (scan base r).head? = none ↔ ∀ i, qualifies (r.drop i) = false := by
  induction r generalizing base with
  | nil => simp [scan, qualifies, channelHit]
  | cons x xs ih =>
    rw [all_miss_cons]
    cases h : qualifies (x :: xs) <;> simp [scan, h, ih]

theorem starts_head_none_iff (r : Reference) :
    (starts r).head? = none ↔ ∀ i, qualifies (r.drop i) = false :=
  scan_head_none r 0

theorem signedMinimum : magnitude (-32768) = 32768 := by decide

theorem thresholdEquality : bounds (List.replicate 5 (-40, -40)) = none := by decide

theorem rightChannelHit : bounds ((0, -41) :: List.replicate 4 (0, -40)) = some (0, 4) := by
  decide

theorem incompleteWindow : bounds (List.replicate 4 (0, -32768)) = none := by decide

def impulse : Reference := List.replicate 6 (0, 0) ++ [(0, -201)] ++ List.replicate 6 (0, 0)

theorem impulseStarts : starts impulse = [2, 3, 4, 5, 6] := by decide
theorem impulseBounds : bounds impulse = some (2, 10) := by decide

end FirstSlice.PcmBounds

-- We specify the upper endpoint on a shared prefix [0, n) of two aligned
-- PCM16 channels. A complete window ends at e and starts at e - 4.
namespace FirstSlice.Historical

abbrev Channel := Nat → Int16

def mass (x : Channel) (i : Nat) : Nat :=
  (x i).toInt.natAbs + (x (i + 1)).toInt.natAbs + (x (i + 2)).toInt.natAbs +
    (x (i + 3)).toInt.natAbs + (x (i + 4)).toInt.natAbs

def Eligible (l r : Channel) (n e : Nat) : Prop :=
  4 ≤ e ∧ e < n ∧ (200 < mass l (e - 4) ∨ 200 < mass r (e - 4))

def Correct (l r : Channel) (n : Nat) (result : Option Nat) : Prop :=
  match result with
  | none => ∀ e, ¬ Eligible l r n e
  | some u => Eligible l r n u ∧ ∀ e, Eligible l r n e → e ≤ u

-- We freeze the scan as well. Its cursor counts from the last sample.
def hit (l r : Channel) (i : Nat) : Bool :=
  decide (200 < mass l i ∨ 200 < mass r i)

def rev (n : Nat) (x : Channel) : Channel := fun j => x (n - 1 - j)

def scan (l r : Channel) (n : Nat) : Nat → Nat → Option Nat
  | _, 0 => none
  | d, k + 1 =>
    if hit (rev n l) (rev n r) d then some (n - 1 - d)
    else scan l r n (d + 1) k

def upper (l r : Channel) (n : Nat) : Option Nat := scan l r n 0 (n - 4)

-- Every returned end is eligible. Every eligible end still in range
-- forces the scan to return an end at least as large.
private theorem covers (l r : Channel) (n d k : Nat) (span : d + k + 4 = n) :
    (∀ u, scan l r n d k = some u → Eligible l r n u) ∧
    (∀ e, Eligible l r n e → e < n - d → ∃ u, scan l r n d k = some u ∧ e ≤ u) := by
  induction k generalizing d with
  | zero =>
    constructor
    · intro u found
      simp [scan] at found
    · rintro e ⟨lo, _, _⟩ lt
      omega
  | succ k ih =>
    have reflect (x : Channel) : mass (rev n x) d = mass x k := by
      unfold mass rev
      rw [show n - 1 - d = k + 4 by omega,
          show n - 1 - (d + 1) = k + 3 by omega,
          show n - 1 - (d + 2) = k + 2 by omega,
          show n - 1 - (d + 3) = k + 1 by omega,
          show n - 1 - (d + 4) = k by omega]
      ac_rfl
    have cursor : hit (rev n l) (rev n r) d = true ↔ Eligible l r n (n - 1 - d) := by
      simp only [hit, decide_eq_true_eq, reflect, Eligible, show n - 1 - d - 4 = k by omega]
      exact ⟨fun h => ⟨by omega, by omega, h⟩, fun h => h.2.2⟩
    by_cases active : hit (rev n l) (rev n r) d = true
    · rw [scan, ite_eq_left active]
      constructor
      · intro u found
        rw [← Option.some.inj found]
        exact cursor.mp active
      · intro e _ lt
        exact ⟨_, rfl, by omega⟩
    · rw [scan, ite_eq_right active]
      have rest := ih (d + 1) (by omega)
      refine ⟨rest.1, ?_⟩
      intro e he lt
      have ne : e ≠ n - 1 - d := fun eq => active (cursor.mpr (eq ▸ he))
      exact rest.2 e he (by omega)

theorem reverse_correct (l r : Channel) (n : Nat) (h : 5 ≤ n) :
    Correct l r n (upper l r n) := by
  obtain ⟨sound, cover⟩ := covers l r n 0 (n - 4) (by omega)
  unfold upper
  cases result : scan l r n 0 (n - 4) with
  | none =>
    intro e he
    obtain ⟨_, found, _⟩ := cover e he he.2.1
    rw [result] at found
    contradiction
  | some u =>
    refine ⟨sound u result, ?_⟩
    intro e he
    obtain ⟨v, found, le⟩ := cover e he he.2.1
    exact (Option.some.inj (found.symm.trans result)) ▸ le

theorem reverse_correct_any_length (l r : Channel) (n : Nat) :
    Correct l r n (upper l r n) := by
  by_cases h : 5 ≤ n
  · exact reverse_correct l r n h
  · unfold upper
    cases hsub : n - 4 with
    | zero =>
      rw [scan]
      intro e he
      obtain ⟨lo, hi, _⟩ := he
      omega
    | succ k => omega

theorem hit_comm (l r : Channel) (i : Nat) : hit l r i = hit r l i := by
  unfold hit
  by_cases hl : 200 < mass l i <;> by_cases hr : 200 < mass r i <;> simp [hl, hr]

theorem scan_exchange (l r : Channel) (n d k : Nat) :
    scan l r n d k = scan r l n d k := by
  induction k generalizing d with
  | zero => rfl
  | succ k ih =>
    rw [scan, scan, hit_comm, ih]

theorem upper_exchange (l r : Channel) (n : Nat) :
    upper l r n = upper r l n :=
  scan_exchange l r n 0 (n - 4)

theorem eligible_exchange (l r : Channel) (n e : Nat) :
    Eligible l r n e ↔ Eligible r l n e := by
  unfold Eligible
  constructor
  · rintro ⟨lo, hi, h | h⟩
    · exact ⟨lo, hi, Or.inr h⟩
    · exact ⟨lo, hi, Or.inl h⟩
  · rintro ⟨lo, hi, h | h⟩
    · exact ⟨lo, hi, Or.inr h⟩
    · exact ⟨lo, hi, Or.inl h⟩

theorem correct_exchange (l r : Channel) (n : Nat) (result : Option Nat) :
    Correct l r n result ↔ Correct r l n result := by
  have elig := eligible_exchange l r n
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

end FirstSlice.Historical

-- Frozen bridge connecting the list-based `PcmBounds` model with the
-- function-based `Historical` reverse scan.
namespace FirstSlice.EndpointBridge

def sampleAt : PcmBounds.Reference → Nat → PcmBounds.Stereo
  | [], _ => (0, 0)
  | s :: _, 0 => s
  | _ :: rest, i + 1 => sampleAt rest i

def leftChannel (r : PcmBounds.Reference) : Historical.Channel := fun i => (sampleAt r i).1
def rightChannel (r : PcmBounds.Reference) : Historical.Channel := fun i => (sampleAt r i).2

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

theorem starts_getLast_some_iff (r : PcmBounds.Reference) (i : Nat) :
    (PcmBounds.starts r).getLast? = some i ↔ LastWindow r i := by
  simpa [PcmBounds.starts] using scan_getLast_lastWindow r 0 i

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

theorem starts_getLast_add_four_eq_upper (r : PcmBounds.Reference) :
    (PcmBounds.starts r).getLast?.map (· + 4) =
      Historical.upper (leftChannel r) (rightChannel r) r.length :=
  correct_unique (leftChannel r) (rightChannel r) r.length _ _
    (starts_getLast_correct r)
    (Historical.reverse_correct_any_length (leftChannel r) (rightChannel r) r.length)

theorem bounds_snd_eq_upper (r : PcmBounds.Reference) :
    (PcmBounds.bounds r).map Prod.snd =
      Historical.upper (leftChannel r) (rightChannel r) r.length := by
  unfold PcmBounds.bounds
  rw [endpoints_map_snd, starts_getLast_add_four_eq_upper]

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

end FirstSlice.EndpointBridge

-- Frozen PCM16 full-scale saturation and signed-16-bit wrapping statements.
namespace FirstSlice.PcmSaturation

def saturatePcm16 (scaled : Int) : Int :=
  min 32767 (max (-32768) scaled)

theorem saturatePcm16_bounds (scaled : Int) :
    -32768 ≤ saturatePcm16 scaled ∧ saturatePcm16 scaled ≤ 32767 := by
  unfold saturatePcm16
  omega

theorem saturatePcm16_roundtrip_int16 (scaled : Int) :
    (Int16.ofInt (saturatePcm16 scaled)).toInt = saturatePcm16 scaled := by
  have hb := saturatePcm16_bounds scaled
  rw [Int16.toInt_ofInt]
  change (saturatePcm16 scaled).bmod 65536 = saturatePcm16 scaled
  rw [Int.bmod_eq_of_le (by omega) (by omega)]

theorem saturatePcm16_pos_full_scale :
    saturatePcm16 32768 = 32767 ∧ (Int16.ofInt (saturatePcm16 32768)).toInt = 32767 := by
  decide

theorem unclamped_pos_full_scale_wraps : (Int16.ofInt 32768).toInt = -32768 := by
  decide

theorem saturatePcm16_neg_full_scale :
    saturatePcm16 (-32768) = -32768 ∧ (Int16.ofInt (saturatePcm16 (-32768))).toInt = -32768 := by
  decide

theorem signedMinimum_widened_magnitude_and_hit :
    PcmBounds.magnitude (-32768 : Int16) = 32768 ∧ 32767 < PcmBounds.magnitude (-32768 : Int16) ∧
      PcmBounds.fiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = true := by
  decide

def wrappingInt16Abs (x : Int16) : Int16 :=
  if x < 0 then -x else x

theorem wrappingInt16Abs_min :
    wrappingInt16Abs (-32768 : Int16) = (-32768 : Int16) ∧
      (wrappingInt16Abs (-32768 : Int16)).toInt = -32768 := by
  decide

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

theorem wrapping_i16_abs_of_min_fails_activity :
    wrappingFiveSampleSum (-32768) (-32768) (-32768) (-32768) (-32768) = -163840 ∧
      wrappingFiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = false ∧
      PcmBounds.fiveSampleHit (-32768) (-32768) (-32768) (-32768) (-32768) = true := by
  decide

end FirstSlice.PcmSaturation

-- Frozen historical McGill block-selection and winning-block statements.
namespace McGillBlock

def block (start : Nat) : Nat := start / 2044

theorem complete_window_in_block (length b i : Nat) :
    (2044 * b ≤ i ∧ i + 5 ≤ 2044 * b + 2048 ∧ i + 5 ≤ length) ↔
      (i + 5 ≤ length ∧ block i = b) := by
  unfold block
  omega

def combine (f : Nat → Nat → Nat) (a b : Option Nat) : Option Nat :=
  Option.casesOn a b (fun x => Option.casesOn b (some x) (fun y => some (f x y)))

def fromBoth (left right : Nat) : Nat :=
  if block left = block right then max left right else min left right

def onset : Option Nat → Option Nat → Option Nat := combine fromBoth

def paperOnset : Option Nat → Option Nat → Option Nat := combine min

def member (b : Nat) (o : Option Nat) : Option Nat :=
  Option.casesOn o none (fun i => if block i = b then some i else none)

def byWinningBlock (left right : Option Nat) : Option Nat :=
  Option.bind (combine min (left.map block) (right.map block)) fun b =>
    combine max (member b left) (member b right)

def First (p : Nat → Prop) (o : Option Nat) : Prop :=
  Option.casesOn o (∀ j, ¬ p j) (fun i => p i ∧ ∀ j, p j → i ≤ j)

theorem first_in_block (p : Nat → Prop) (hit : Option Nat) (b : Nat)
    (first : First p hit) (early : ∀ i, hit = some i → b ≤ block i) :
    First (fun j => block j = b ∧ p j) (member b hit) := by
  cases hit with
  | none => exact fun j h => first j h.2
  | some i =>
    by_cases same : block i = b
    · simp only [member, ite_eq_left same, First]
      exact ⟨⟨same, first.1⟩, fun j h => first.2 j h.2⟩
    · simp only [member, ite_eq_right same, First]
      intro j h
      have ordered := first.2 j h.2
      have before := early i rfl
      have inBlock := h.1
      unfold block at same before inBlock
      omega

theorem onset_eq_byWinningBlock (left right : Option Nat) :
    onset left right = byWinningBlock left right := by
  cases left with
  | none =>
    cases right <;> simp [onset, byWinningBlock, combine, member]
  | some l =>
    cases right with
    | none => simp [onset, byWinningBlock, combine, member]
    | some r =>
      by_cases same : block l = block r
      · simp [onset, fromBoth, byWinningBlock, combine, member, same]
      · by_cases order : block l < block r
        · have le : l ≤ r := by unfold block at order; omega
          simp [onset, fromBoth, byWinningBlock, combine, member, same, Ne.symm same,
            Nat.min_eq_left (Nat.le_of_lt order), Nat.min_eq_left le]
        · have before : block r ≤ block l := by omega
          have le : r ≤ l := by unfold block at order same; omega
          simp [onset, fromBoth, byWinningBlock, combine, member, same,
            Nat.min_eq_right before, Nat.min_eq_right le]

private theorem both_delay (l r : Nat) :
    min l r ≤ fromBoth l r ∧ fromBoth l r ≤ min l r + 2043 := by
  unfold fromBoth
  split
  next same => unfold block at same; omega
  next => omega

theorem onset_delay (left right : Option Nat) (historical paper : Nat)
    (h : onset left right = some historical) (p : paperOnset left right = some paper) :
    paper ≤ historical ∧ historical ≤ paper + 2043 := by
  cases left with
  | none =>
    cases right <;> simp_all [onset, paperOnset, combine]
  | some l =>
    cases right with
    | none => simp_all [onset, paperOnset, combine]
    | some r =>
      change some (fromBoth l r) = some historical at h
      change some (min l r) = some paper at p
      rw [← Option.some.inj h, ← Option.some.inj p]
      exact both_delay l r

theorem onset_delay_tight : onset (some 2044) (some 4087) = some 4087 ∧
    paperOnset (some 2044) (some 4087) = some 2044 ∧ 4087 - 2044 = 2043 ∧
    onset (some 2044) (some 4088) = some 2044 := by decide

def latest : Option Nat → Option Nat → Option Nat := combine max

theorem first_exists (p : Nat → Prop) : ∃ a, First p a := by
  classical
  by_cases found : ∃ j, p j
  · obtain ⟨n, good⟩ := found
    suffices ∀ m : Nat, (∃ j, j ≤ m ∧ p j) → ∃ a, First p a from
      this n ⟨n, Nat.le_refl _, good⟩
    intro m
    induction m with
    | zero =>
      rintro ⟨j, hj, pj⟩
      have eq : j = 0 := by omega
      subst j
      exact ⟨some 0, pj, fun k _ => Nat.zero_le k⟩
    | succ m ih =>
      intro existsHit
      by_cases earlier : ∃ k, k ≤ m ∧ p k
      · exact ih earlier
      · obtain ⟨j, bound, pj⟩ := existsHit
        refine ⟨some j, pj, fun k pk => ?_⟩
        by_cases le : j ≤ k
        · exact le
        · exact (earlier ⟨k, by omega, pk⟩).elim
  · exact ⟨none, fun j pj => found ⟨j, pj⟩⟩

private theorem first_unique {p : Nat → Prop} {x y : Option Nat}
    (hx : First p x) (hy : First p y) : x = y := by
  cases x with
  | none =>
    cases y with
    | none => rfl
    | some j => exact (hx j hy.1).elim
  | some i =>
    cases y with
    | none => exact (hy i hx.1).elim
    | some j => exact congrArg some (Nat.le_antisymm (hx.2 j hy.1) (hy.2 i hx.1))

private theorem earliest_active (left right : Option Nat) (b : Nat)
    (lowerL : ∀ i, left = some i → b ≤ block i)
    (lowerR : ∀ i, right = some i → b ≤ block i)
    (active : member b left ≠ none ∨ member b right ≠ none) :
    combine min (left.map block) (right.map block) = some b := by
  cases left with
  | none =>
    cases right with
    | none => simp [member] at active
    | some r =>
      by_cases atR : block r = b
      · simp [combine, atR]
      · simp [member, atR] at active
  | some l =>
    cases right with
    | none =>
      by_cases atL : block l = b
      · simp [combine, atL]
      · simp [member, atL] at active
    | some r =>
      by_cases atL : block l = b
      · simp [combine, atL, Nat.min_eq_left (lowerR r rfl)]
      · by_cases atR : block r = b
        · simp [combine, atR, Nat.min_eq_right (lowerL l rfl)]
        · simp [member, atL, atR] at active

theorem onset_of_winning (L R : Nat → Prop) (firstL firstR localL localR : Option Nat)
    (b : Nat) (fl : First L firstL) (fr : First R firstR) (aligned : b % 2044 = 0)
    (prior : ∀ j, j < b → ¬ (L j ∨ R j))
    (ll : First (fun j => block j = block b ∧ L j) localL)
    (lr : First (fun j => block j = block b ∧ R j) localR)
    (hit : localL ≠ none ∨ localR ≠ none) :
    onset firstL firstR = latest localL localR := by
  have cut (j : Nat) : block j < block b ↔ j < b := by unfold block; omega
  have lower (j : Nat) (qual : L j ∨ R j) : block b ≤ block j := by
    by_cases le : block b ≤ block j
    · exact le
    · exact (prior j ((cut j).mp (by omega)) qual).elim
  have lowerL (i : Nat) (eq : firstL = some i) : block b ≤ block i := by
    rw [eq] at fl
    exact lower i (.inl fl.1)
  have lowerR (i : Nat) (eq : firstR = some i) : block b ≤ block i := by
    rw [eq] at fr
    exact lower i (.inr fr.1)
  have leftEq := first_unique ll (first_in_block L firstL (block b) fl lowerL)
  have rightEq := first_unique lr (first_in_block R firstR (block b) fr lowerR)
  rw [leftEq, rightEq] at hit ⊢
  exact (onset_eq_byWinningBlock firstL firstR).trans
    (congrArg (fun w : Option Nat => w.bind fun k => latest (member k firstL) (member k firstR))
      (earliest_active firstL firstR (block b) lowerL lowerR hit))

end McGillBlock

-- Frozen critical-band / FFT-bin overlap geometry statements.
namespace BandGeometry

def intersectionTicks (binLo binHi bandLo bandHi : Int) : Int :=
  max 0 (min binHi bandHi - max binLo bandLo)

def binWidth : Int := 93750

def binNumerator (k : Nat) (bandLo bandHi : Int) : Int :=
  let center := (k : Int) * binWidth
  intersectionTicks (center - 46875) (center + 46875) bandLo bandHi

theorem numerator_bounds (k : Nat) (lo hi : Int) :
    0 ≤ binNumerator k lo hi ∧ binNumerator k lo hi ≤ binWidth := by
  have centered (c : Int) :
      0 ≤ intersectionTicks (c - 46875) (c + 46875) lo hi ∧
      intersectionTicks (c - 46875) (c + 46875) lo hi ≤ 93750 := by
    unfold intersectionTicks
    omega
  exact centered ((k : Int) * binWidth)

theorem disjoint_zero (l r a b : Int) (apart : b ≤ l ∨ r ≤ a) :
    intersectionTicks l r a b = 0 := by
  unfold intersectionTicks
  omega

theorem shared_edge (l r a cut b : Int) (left : a ≤ cut) (right : cut ≤ b) :
    intersectionTicks l r a cut + intersectionTicks l r cut b =
      intersectionTicks l r a b := by
  unfold intersectionTicks
  omega

theorem edge_witnesses_exact :
    binNumerator 40 (4 * 893091) (4 * 933113) = 29327 ∧
    binNumerator 40 (4 * 893091) (4 * 933119) = 29351 ∧
    binNumerator 164 (4 * 3853817) (4 * 3995399) = 6607 ∧
    binNumerator 164 (4 * 3853348) (4 * 3995399) = 8483 ∧
    binNumerator 197 (4 * 4452890) (4 * 4643482) = 93750 ∧
    binNumerator 197 (4 * 4452890) (4 * 4616482) = 44053 ∧
    binNumerator 198 (4 * 4452890) (4 * 4643482) = 58303 ∧
    binNumerator 198 (4 * 4452890) (4 * 4616482) = 0 := by
  decide +kernel

def edgeRow (bin band : Nat) (lo hi newLo newHi : Int) : String :=
  let historical := binNumerator bin (4 * lo) (4 * hi)
  let printed := binNumerator bin (4 * newLo) (4 * newHi)
  s!"{bin}\t{band}\t{historical}\t{printed}\n"

def edgeRows : String :=
  edgeRow 40 28 893091 933113 893091 933119 ++
  edgeRow 164 66 3853817 3995399 3853348 3995399 ++
  edgeRow 197 70 4452890 4643482 4452890 4616482 ++
  edgeRow 198 70 4452890 4643482 4452890 4616482

theorem edge_witnesses :
    edgeRows =
      "40\t28\t29327\t29351\n164\t66\t6607\t8483\n197\t70\t93750\t44053\n198\t70\t58303\t0\n" := by
  decide +kernel

end BandGeometry

-- Frozen block-candidate list stability statements.
namespace TwoF.Bounds

def blockStart (a b : Option Nat) : Option Nat :=
  Option.casesOn a b (fun x => Option.casesOn b (some x) (fun y => some (max x y)))

def firstActive : List (Option Nat) → Option Nat
  | [] => none
  | head :: rest => Option.casesOn head (firstActive rest) some

theorem firstActive_append (xs ys : List (Option Nat)) :
    firstActive (xs ++ ys) =
      Option.casesOn (motive := fun _ => Option Nat) (firstActive xs) (firstActive ys) some := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | none => exact ih
    | some _ => rfl

theorem laterBlocksPreserveStart (pre rest : List (Option Nat)) (s : Nat)
    (hit : firstActive pre = some s) :
    firstActive (pre ++ rest) = some s := by
  rw [firstActive_append, hit]

theorem delayedRightChannel (later : List (Option Nat)) :
    firstActive (blockStart (some 0) none :: later) = some 0 := rfl

end TwoF.Bounds

-- Frozen exact rational weighted-mean, weight-gradient, and JVP statements.
namespace WeightedMean

private theorem int_mul_nonneg_of_pos {a b : Int} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a * b := by
  by_cases hz : a = 0
  · rw [hz, Int.zero_mul]
    omega
  · have hpos := Int.mul_pos (by omega : 0 < a) hb
    omega

private theorem int_mul_left_comm (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← Int.mul_assoc, Int.mul_comm a b, Int.mul_assoc]

private theorem int_mul_right_cancel {a b k : Int} (hk : 0 < k) (h : a * k = b * k) : a = b := by
  have hsub : (a - b) * k = 0 := by
    rw [Int.sub_mul, h, Int.sub_self]
  by_cases hgt : 0 < a - b
  · have hpos := Int.mul_pos hgt hk
    omega
  · by_cases hlt : a - b < 0
    · have hneg : 0 < -(a - b) := by omega
      have hpos := Int.mul_pos hneg hk
      rw [Int.neg_mul, hsub] at hpos
      omega
    · omega

structure Frac where
  num : Int
  den : Int
  den_pos : 0 < den

def Frac.zero : Frac := ⟨0, 1, by decide⟩

def Frac.eqv (a b : Frac) : Prop :=
  a.num * b.den = b.num * a.den

def Frac.add (a b : Frac) : Frac :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def Frac.sub (a b : Frac) : Frac :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def Frac.mul (a b : Frac) : Frac :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def Frac.divPos (a b : Frac) (hb : 0 < b.num) : Frac :=
  ⟨a.num * b.den, a.den * b.num, Int.mul_pos a.den_pos hb⟩

def Frac.nonneg (a : Frac) : Prop := 0 ≤ a.num

def Frac.pos (a : Frac) : Prop := 0 < a.num

private theorem eqv_symm {a b : Frac} (h : Frac.eqv a b) : Frac.eqv b a :=
  h.symm

private theorem eqv_trans {a b c : Frac} (hab : Frac.eqv a b) (hbc : Frac.eqv b c) :
    Frac.eqv a c := by
  unfold Frac.eqv at hab hbc ⊢
  apply int_mul_right_cancel b.den_pos
  calc
    (a.num * c.den) * b.den = (a.num * b.den) * c.den := by
      simp only [int_mul_left_comm, Int.mul_comm]
    _ = (b.num * a.den) * c.den := by rw [hab]
    _ = (b.num * c.den) * a.den := by
      simp only [int_mul_left_comm, Int.mul_comm]
    _ = (c.num * b.den) * a.den := by rw [hbc]
    _ = (c.num * a.den) * b.den := by
      simp only [int_mul_left_comm, Int.mul_comm]

private theorem add_eqv {a a' b b' : Frac} (ha : Frac.eqv a a') (hb : Frac.eqv b b') :
    Frac.eqv (Frac.add a b) (Frac.add a' b') := by
  unfold Frac.eqv at ha hb ⊢
  dsimp only [Frac.add]
  have h1 : (a.num * b.den) * (a'.den * b'.den) = (a'.num * b'.den) * (a.den * b.den) := by
    calc
      (a.num * b.den) * (a'.den * b'.den) = (a.num * a'.den) * (b.den * b'.den) := by
        simp only [int_mul_left_comm, Int.mul_comm]
      _ = (a'.num * a.den) * (b.den * b'.den) := by rw [ha]
      _ = (a'.num * b'.den) * (a.den * b.den) := by
        simp only [int_mul_left_comm, Int.mul_comm]
  have h2 : (b.num * a.den) * (a'.den * b'.den) = (b'.num * a'.den) * (a.den * b.den) := by
    calc
      (b.num * a.den) * (a'.den * b'.den) = (b.num * b'.den) * (a.den * a'.den) := by
        simp only [int_mul_left_comm, Int.mul_comm]
      _ = (b'.num * b.den) * (a.den * a'.den) := by rw [hb]
      _ = (b'.num * a'.den) * (a.den * b.den) := by
        simp only [int_mul_left_comm, Int.mul_comm]
  rw [Int.add_mul, Int.add_mul, h1, h2]

private theorem add_zero_eqv (a : Frac) : Frac.eqv (Frac.add a Frac.zero) a := by
  unfold Frac.eqv Frac.add Frac.zero
  simp only [Int.mul_one, Int.zero_mul, Int.add_zero]

private theorem sub_eqv_right (x : Frac) {a b : Frac} (h : Frac.eqv a b) :
    Frac.eqv (Frac.sub x a) (Frac.sub x b) := by
  unfold Frac.eqv at h ⊢
  dsimp only [Frac.sub]
  have h1 : (x.num * a.den) * (x.den * b.den) = (x.num * b.den) * (x.den * a.den) := by
    simp only [int_mul_left_comm, Int.mul_comm]
  have h2 : (a.num * x.den) * (x.den * b.den) = (b.num * x.den) * (x.den * a.den) := by
    calc
      (a.num * x.den) * (x.den * b.den) = (a.num * b.den) * (x.den * x.den) := by
        simp only [int_mul_left_comm, Int.mul_comm]
      _ = (b.num * a.den) * (x.den * x.den) := by rw [h]
      _ = (b.num * x.den) * (x.den * a.den) := by
        simp only [int_mul_left_comm, Int.mul_comm]
  rw [Int.sub_mul, Int.sub_mul, h1, h2]

private theorem mul_eqv_right (w : Frac) {a b : Frac} (h : Frac.eqv a b) :
    Frac.eqv (Frac.mul w a) (Frac.mul w b) := by
  unfold Frac.eqv at h ⊢
  dsimp only [Frac.mul]
  calc
    (w.num * a.num) * (w.den * b.den) = (w.num * w.den) * (a.num * b.den) := by
      simp only [int_mul_left_comm, Int.mul_comm]
    _ = (w.num * w.den) * (b.num * a.den) := by rw [h]
    _ = (w.num * b.num) * (w.den * a.den) := by
      simp only [int_mul_left_comm, Int.mul_comm]

private theorem mul_add_eqv (a b c : Frac) :
    Frac.eqv (Frac.add (Frac.mul a c) (Frac.mul b c)) (Frac.mul (Frac.add a b) c) := by
  unfold Frac.eqv Frac.add Frac.mul
  simp only [Int.mul_add, int_mul_left_comm, Int.mul_comm]

private theorem mul_add_left_eqv (w a b : Frac) :
    Frac.eqv (Frac.add (Frac.mul w a) (Frac.mul w b)) (Frac.mul w (Frac.add a b)) := by
  unfold Frac.eqv Frac.add Frac.mul
  simp only [Int.mul_add, int_mul_left_comm, Int.mul_comm]

private theorem divPos_eqv_left {a b totalW : Frac} (h : Frac.eqv a b) (hW : Frac.pos totalW) :
    Frac.eqv (Frac.divPos a totalW hW) (Frac.divPos b totalW hW) := by
  unfold Frac.eqv at h ⊢
  dsimp only [Frac.divPos]
  calc
    (a.num * totalW.den) * (b.den * totalW.num) = (a.num * b.den) * (totalW.den * totalW.num) := by
      simp only [int_mul_left_comm, Int.mul_comm]
    _ = (b.num * a.den) * (totalW.den * totalW.num) := by rw [h]
    _ = (b.num * totalW.den) * (a.den * totalW.num) := by
      simp only [int_mul_left_comm, Int.mul_comm]

private theorem divPos_eqv_of_mul_eqv {num totalW c : Frac} (hW : Frac.pos totalW)
    (h : Frac.eqv num (Frac.mul totalW c)) :
    Frac.eqv (Frac.divPos num totalW hW) c := by
  unfold Frac.divPos Frac.eqv
  unfold Frac.eqv Frac.mul at h
  calc
    (num.num * totalW.den) * c.den = num.num * (totalW.den * c.den) := by rw [Int.mul_assoc]
    _ = (totalW.num * c.num) * num.den := h
    _ = c.num * (num.den * totalW.num) := by
      simp only [int_mul_left_comm, Int.mul_comm]

def weightSum : List (Frac × Frac) → Frac
  | [] => Frac.zero
  | (_, w) :: rest => Frac.add w (weightSum rest)

def weightedNum : List (Frac × Frac) → Frac
  | [] => Frac.zero
  | (x, w) :: rest => Frac.add (Frac.mul w x) (weightedNum rest)

def weightedMean (obs : List (Frac × Frac)) (hW : Frac.pos (weightSum obs)) : Frac :=
  Frac.divPos (weightedNum obs) (weightSum obs) hW

def weightGrad (x mean totalW : Frac) (hW : Frac.pos totalW) : Frac :=
  Frac.divPos (Frac.sub x mean) totalW hW

def jvpWeightNum : List (Frac × Frac) → Frac → Frac
  | [], _ => Frac.zero
  | (x, dw) :: rest, mean => Frac.add (Frac.mul dw (Frac.sub x mean)) (jvpWeightNum rest mean)

def jvpWeight (xDw : List (Frac × Frac)) (mean totalW : Frac) (hW : Frac.pos totalW) : Frac :=
  Frac.divPos (jvpWeightNum xDw mean) totalW hW

theorem weightSum_nonneg (obs : List (Frac × Frac)) (hnn : ∀ p ∈ obs, Frac.nonneg p.2) :
    Frac.nonneg (weightSum obs) := by
  induction obs with
  | nil =>
    dsimp only [weightSum, Frac.nonneg, Frac.zero]
    omega
  | cons p rest ih =>
    rcases p with ⟨x, w⟩
    have hw : 0 ≤ w.num := hnn (x, w) (List.Mem.head rest)
    have hr : 0 ≤ (weightSum rest).num := ih (fun q hq => hnn q (List.Mem.tail _ hq))
    dsimp only [weightSum, Frac.nonneg, Frac.add]
    have h1 := int_mul_nonneg_of_pos hw (weightSum rest).den_pos
    have h2 := int_mul_nonneg_of_pos hr w.den_pos
    omega

theorem weightSum_pos (obs : List (Frac × Frac)) (hnn : ∀ p ∈ obs, Frac.nonneg p.2)
    (hex : ∃ p ∈ obs, Frac.pos p.2) : Frac.pos (weightSum obs) := by
  induction obs with
  | nil =>
    rcases hex with ⟨_, hp, _⟩
    cases hp
  | cons p rest ih =>
    rcases p with ⟨x, w⟩
    have hw : 0 ≤ w.num := hnn (x, w) (List.Mem.head rest)
    have hrest_nn : ∀ q ∈ rest, Frac.nonneg q.2 := fun q hq => hnn q (List.Mem.tail _ hq)
    have hr : 0 ≤ (weightSum rest).num := weightSum_nonneg rest hrest_nn
    dsimp only [weightSum, Frac.pos, Frac.add]
    rcases hex with ⟨q, hq, hqpos⟩
    cases hq with
    | head =>
      dsimp only [Frac.pos] at hqpos
      have h1 := Int.mul_pos hqpos (weightSum rest).den_pos
      have h2 := int_mul_nonneg_of_pos hr w.den_pos
      omega
    | tail _ hqrest =>
      have h1 := int_mul_nonneg_of_pos hw (weightSum rest).den_pos
      have h2 := Int.mul_pos (ih hrest_nn ⟨q, hqrest, hqpos⟩) w.den_pos
      omega

theorem constant_weightedNum (obs : List (Frac × Frac)) (c : Frac)
    (hconst : ∀ p ∈ obs, Frac.eqv p.1 c) :
    Frac.eqv (weightedNum obs) (Frac.mul (weightSum obs) c) := by
  induction obs with
  | nil =>
    unfold weightedNum weightSum Frac.eqv Frac.mul Frac.zero
    simp only [Int.zero_mul]
  | cons p rest ih =>
    rcases p with ⟨x, w⟩
    have hx : Frac.eqv x c := hconst (x, w) (List.Mem.head rest)
    have hrest := ih (fun q hq => hconst q (List.Mem.tail _ hq))
    unfold weightedNum weightSum
    exact eqv_trans (add_eqv (mul_eqv_right w hx) hrest) (mul_add_eqv w (weightSum rest) c)

theorem constant_weightedMean (obs : List (Frac × Frac)) (c : Frac)
    (hconst : ∀ p ∈ obs, Frac.eqv p.1 c) (hW : Frac.pos (weightSum obs)) :
    Frac.eqv (weightedMean obs hW) c :=
  divPos_eqv_of_mul_eqv hW (constant_weightedNum obs c hconst)

theorem constant_weightGrad_zero (obs : List (Frac × Frac)) (c x : Frac)
    (hconst : ∀ p ∈ obs, Frac.eqv p.1 c) (hx : Frac.eqv x c)
    (hW : Frac.pos (weightSum obs)) :
    Frac.eqv (weightGrad x (weightedMean obs hW) (weightSum obs) hW) Frac.zero := by
  have hmean := constant_weightedMean obs c hconst hW
  have hxmean : Frac.eqv x (weightedMean obs hW) := eqv_trans hx (eqv_symm hmean)
  unfold weightGrad Frac.divPos Frac.sub Frac.eqv Frac.zero
  unfold Frac.eqv at hxmean
  rw [hxmean, Int.sub_self]
  simp only [Int.zero_mul]

private theorem jvpWeightNum_zero_of_eqv (xDw : List (Frac × Frac)) (mean : Frac)
    (h : ∀ q ∈ xDw, Frac.eqv q.1 mean) : (jvpWeightNum xDw mean).num = 0 := by
  induction xDw with
  | nil => rfl
  | cons q rest ih =>
    rcases q with ⟨x, dw⟩
    have hx : Frac.eqv x mean := h (x, dw) (List.Mem.head rest)
    have hrest : (jvpWeightNum rest mean).num = 0 := ih (fun r hr => h r (List.Mem.tail _ hr))
    unfold jvpWeightNum Frac.add Frac.mul Frac.sub
    unfold Frac.eqv at hx
    simp only [hx, Int.sub_self, hrest, Int.mul_zero, Int.zero_mul, Int.add_zero]

private theorem jvpWeightNum_eqv_mean (xDw : List (Frac × Frac)) {m1 m2 : Frac}
    (hm : Frac.eqv m1 m2) :
    Frac.eqv (jvpWeightNum xDw m1) (jvpWeightNum xDw m2) := by
  induction xDw with
  | nil => rfl
  | cons q rest ih =>
    rcases q with ⟨x, dw⟩
    unfold jvpWeightNum
    exact add_eqv (mul_eqv_right dw (sub_eqv_right x hm)) ih

private theorem jvpWeight_eqv_mean (xDw : List (Frac × Frac)) {m1 m2 : Frac}
    (hm : Frac.eqv m1 m2) (totalW : Frac) (hW : Frac.pos totalW) :
    Frac.eqv (jvpWeight xDw m1 totalW hW) (jvpWeight xDw m2 totalW hW) :=
  divPos_eqv_left (jvpWeightNum_eqv_mean xDw hm) hW

theorem constant_jvpWeight_zero (obs xDw : List (Frac × Frac)) (c : Frac)
    (hconst : ∀ p ∈ obs, Frac.eqv p.1 c) (hconstDw : ∀ q ∈ xDw, Frac.eqv q.1 c)
    (hW : Frac.pos (weightSum obs)) :
    Frac.eqv (jvpWeight xDw (weightedMean obs hW) (weightSum obs) hW) Frac.zero := by
  have hmean := constant_weightedMean obs c hconst hW
  have hnum :=
    jvpWeightNum_zero_of_eqv xDw (weightedMean obs hW)
      (fun q hq => eqv_trans (hconstDw q hq) (eqv_symm hmean))
  unfold jvpWeight Frac.divPos Frac.eqv Frac.zero
  rw [hnum]
  simp only [Int.zero_mul]

theorem singleWeightPos (c w : Frac) (hw : Frac.pos w) : Frac.pos (weightSum [(c, w)]) := by
  dsimp only [weightSum, Frac.add, Frac.zero, Frac.pos] at hw ⊢
  omega

theorem single_observation_mean_and_zero_deriv (c w dw : Frac) (hw : Frac.pos w) :
    let hW := singleWeightPos c w hw
    Frac.eqv (weightedMean [(c, w)] hW) c ∧
    Frac.eqv (weightGrad c (weightedMean [(c, w)] hW) (weightSum [(c, w)]) hW) Frac.zero ∧
    Frac.eqv (jvpWeight [(c, dw)] (weightedMean [(c, w)] hW) (weightSum [(c, w)]) hW) Frac.zero := by
  have hconst : ∀ p ∈ ([(c, w)] : List (Frac × Frac)), Frac.eqv p.1 c := by
    intro p hp
    cases hp with
    | head => rfl
    | tail _ h => cases h
  have hconstDw : ∀ q ∈ ([(c, dw)] : List (Frac × Frac)), Frac.eqv q.1 c := by
    intro q hq
    cases hq with
    | head => rfl
    | tail _ h => cases h
  exact ⟨
    constant_weightedMean [(c, w)] c hconst (singleWeightPos c w hw),
    constant_weightGrad_zero [(c, w)] c c hconst rfl (singleWeightPos c w hw),
    constant_jvpWeight_zero [(c, w)] [(c, dw)] c hconst hconstDw (singleWeightPos c w hw)
  ⟩

theorem pairSameWeightPos (x1 x2 w : Frac) (hw : Frac.pos w) :
    Frac.pos (weightSum [(x1, w), (x2, w)]) := by
  dsimp only [weightSum, Frac.add, Frac.zero, Frac.pos] at hw ⊢
  have h1 : 0 < w.num * (w.den * 1) := Int.mul_pos hw (Int.mul_pos w.den_pos (by omega))
  have h2 : 0 < (w.num * 1 + 0 * w.den) * w.den := Int.mul_pos (by omega) w.den_pos
  omega

private theorem opposing_add_eqv_double (c d : Frac) :
    Frac.eqv (Frac.add (Frac.sub c d) (Frac.add c d)) (Frac.add c c) := by
  unfold Frac.eqv Frac.add Frac.sub
  have hcancel :
      (c.num * d.den - d.num * c.den) * (c.den * d.den) +
        (c.num * d.den + d.num * c.den) * (c.den * d.den) =
      (c.num * d.den) * (c.den * d.den) + (c.num * d.den) * (c.den * d.den) := by
    rw [Int.sub_mul, Int.add_mul]
    omega
  rw [hcancel]
  simp only [Int.mul_add, int_mul_left_comm, Int.mul_comm]

private theorem opposing_jvp_num_zero (c d dw : Frac) :
    (jvpWeightNum [(Frac.sub c d, dw), (Frac.add c d, dw)] c).num = 0 := by
  dsimp only [jvpWeightNum, Frac.add, Frac.sub, Frac.mul, Frac.zero]
  have h1 : (c.num * d.den - d.num * c.den) * c.den - c.num * (c.den * d.den) =
      -(d.num * c.den * c.den) := by
    have hm : (c.num * d.den) * c.den = c.num * (c.den * d.den) := by
      simp only [int_mul_left_comm, Int.mul_comm]
    rw [Int.sub_mul, hm]
    omega
  have h2 : (c.num * d.den + d.num * c.den) * c.den - c.num * (c.den * d.den) =
      d.num * c.den * c.den := by
    have hm : (c.num * d.den) * c.den = c.num * (c.den * d.den) := by
      simp only [int_mul_left_comm, Int.mul_comm]
    rw [Int.add_mul, hm]
    omega
  change (dw.num * ((c.num * d.den - d.num * c.den) * c.den - c.num * (c.den * d.den))) *
      ((dw.den * ((c.den * d.den) * c.den)) * 1) +
      ((dw.num * ((c.num * d.den + d.num * c.den) * c.den - c.num * (c.den * d.den))) * 1 +
        0 * (dw.den * ((c.den * d.den) * c.den))) *
      (dw.den * ((c.den * d.den) * c.den)) = 0
  rw [h1, h2]
  simp only [Int.mul_one, Int.zero_mul, Int.add_zero, Int.mul_neg, Int.neg_mul]
  omega

theorem canceling_opposing_jvp_zero (c d w dw : Frac) (hw : Frac.pos w) :
    let x1 := Frac.sub c d
    let x2 := Frac.add c d
    let obs := [(x1, w), (x2, w)]
    let hW := pairSameWeightPos x1 x2 w hw
    Frac.eqv (weightedMean obs hW) c ∧
    Frac.eqv (jvpWeight [(x1, dw), (x2, dw)] (weightedMean obs hW) (weightSum obs) hW) Frac.zero ∧
    Frac.eqv (jvpWeight [(x1, dw), (x2, dw)] c (weightSum obs) hW) Frac.zero := by
  let x1 := Frac.sub c d
  let x2 := Frac.add c d
  let obs := [(x1, w), (x2, w)]
  let hW := pairSameWeightPos x1 x2 w hw
  have hnum_step1 : Frac.eqv (weightedNum obs) (Frac.add (Frac.mul w x1) (Frac.mul w x2)) := by
    dsimp only [obs, weightedNum]
    exact add_eqv rfl (add_zero_eqv (Frac.mul w x2))
  have hnum_step2 :
      Frac.eqv (Frac.add (Frac.mul w x1) (Frac.mul w x2)) (Frac.mul w (Frac.add c c)) :=
    eqv_trans (mul_add_left_eqv w x1 x2) (mul_eqv_right w (opposing_add_eqv_double c d))
  have hnum_step3 : Frac.eqv (Frac.mul w (Frac.add c c)) (Frac.mul (Frac.add w w) c) := by
    unfold Frac.eqv Frac.mul Frac.add
    simp only [Int.mul_add, int_mul_left_comm, Int.mul_comm]
  have hws_step : Frac.eqv (weightSum obs) (Frac.add w w) := by
    dsimp only [obs, weightSum]
    exact add_eqv rfl (add_zero_eqv w)
  have hnum_step4 : Frac.eqv (Frac.mul (Frac.add w w) c) (Frac.mul (weightSum obs) c) := by
    have hsym := eqv_symm hws_step
    unfold Frac.eqv at hsym ⊢
    dsimp only [Frac.mul]
    calc
      ((Frac.add w w).num * c.num) * ((weightSum obs).den * c.den)
          = ((Frac.add w w).num * (weightSum obs).den) * (c.num * c.den) := by
        simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
      _ = ((weightSum obs).num * (Frac.add w w).den) * (c.num * c.den) := by rw [hsym]
      _ = ((weightSum obs).num * c.num) * ((Frac.add w w).den * c.den) := by
        simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
  have hnum : Frac.eqv (weightedNum obs) (Frac.mul (weightSum obs) c) :=
    eqv_trans hnum_step1 (eqv_trans hnum_step2 (eqv_trans hnum_step3 hnum_step4))
  have hmean : Frac.eqv (weightedMean obs hW) c :=
    divPos_eqv_of_mul_eqv hW hnum
  have hjvp_c : Frac.eqv (jvpWeight [(x1, dw), (x2, dw)] c (weightSum obs) hW) Frac.zero := by
    unfold jvpWeight Frac.divPos Frac.eqv Frac.zero
    rw [opposing_jvp_num_zero c d dw]
    simp only [Int.zero_mul]
  have hjvp_mean :
      Frac.eqv (jvpWeight [(x1, dw), (x2, dw)] (weightedMean obs hW) (weightSum obs) hW) Frac.zero :=
    eqv_trans (jvpWeight_eqv_mean [(x1, dw), (x2, dw)] hmean (weightSum obs) hW) hjvp_c
  exact ⟨hmean, hjvp_mean, hjvp_c⟩

end WeightedMean

namespace MetricState

def int64Max : Nat := 9223372036854775807

def stateConsistent (sumScaled total : Nat) : Prop :=
  total = 0 → sumScaled = 0

-- Every rank contributes a nonnegative count. A prefix may include every rank.
theorem metric_rank_prefix_bound (counts : List Nat) :
    (∀ front back : List Nat, counts = front ++ back → front.sum ≤ int64Max) ↔
      counts.sum ≤ int64Max := by
  constructor
  · intro h
    exact h counts [] (List.append_nil counts).symm
  · intro h front back heq
    rw [heq, List.sum_append] at h
    exact Nat.le_trans (Nat.le_add_right front.sum back.sum) h

theorem checked_int64_add_precondition (cur inc : Nat)
    (hcur : cur ≤ int64Max) (hinc : inc ≤ int64Max) :
    (cur + inc ≤ int64Max ↔ cur ≤ int64Max - inc) ∧
    (cur + inc ≤ int64Max ↔ inc ≤ int64Max - cur) ∧
    (int64Max - inc < cur → int64Max < cur + inc) ∧
    (cur = int64Max → 0 < inc → int64Max < cur + inc) ∧
    (cur = inc → int64Max / 2 < cur → int64Max < cur + inc) ∧
    2 ^ 63 = int64Max + 1 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, by decide⟩
  · constructor <;> intro h <;> omega
  · constructor <;> intro h <;> omega
  · intro h
    omega
  · intro hEq hPos
    omega
  · intro hEq hHalf
    omega

theorem metric_state_consistency_preserved (s1 t1 s2 t2 : Nat)
    (h1 : stateConsistent s1 t1) (h2 : stateConsistent s2 t2) :
    stateConsistent 0 0 ∧
    (0 < s1 → ¬ stateConsistent s1 0) ∧
    ((t1 = 0 ∧ s1 = 0) ∨ 0 < t1) ∧
    stateConsistent (s1 + s2) (t1 + t2) ∧
    (0 < t1 → 0 < t1 + t2) := by
  refine ⟨fun _ => rfl, ?_, ?_, ?_, ?_⟩
  · intro hs hcon
    have hEq := hcon rfl
    omega
  · by_cases ht : t1 = 0
    · exact Or.inl ⟨ht, h1 ht⟩
    · exact Or.inr (by omega)
  · intro hsum
    have ht1 : t1 = 0 := by omega
    have ht2 : t2 = 0 := by omega
    have hs1 : s1 = 0 := h1 ht1
    have hs2 : s2 = 0 := h2 ht2
    omega
  · intro ht
    omega

theorem metric_state_checked_addition_contract (cur inc s1 t1 s2 t2 : Nat)
    (hcur : cur ≤ int64Max) (hinc : inc ≤ int64Max)
    (h1 : stateConsistent s1 t1) (h2 : stateConsistent s2 t2) :
    ((cur + inc ≤ int64Max ↔ cur ≤ int64Max - inc) ∧
     (cur + inc ≤ int64Max ↔ inc ≤ int64Max - cur) ∧
     (int64Max - inc < cur → int64Max < cur + inc) ∧
     (cur = int64Max → 0 < inc → int64Max < cur + inc) ∧
     (cur = inc → int64Max / 2 < cur → int64Max < cur + inc) ∧
     2 ^ 63 = int64Max + 1) ∧
    (stateConsistent 0 0 ∧
     (0 < s1 → ¬ stateConsistent s1 0) ∧
     ((t1 = 0 ∧ s1 = 0) ∨ 0 < t1) ∧
     stateConsistent (s1 + s2) (t1 + t2) ∧
     (0 < t1 → 0 < t1 + t2)) :=
  ⟨checked_int64_add_precondition cur inc hcur hinc,
   metric_state_consistency_preserved s1 t1 s2 t2 h1 h2⟩

end MetricState

namespace Verification

def halfEnd (k : Nat) := 1024 * k + 1023
def intersects (l u k : Nat) := 1024 * k ≤ u ∧ l < 1024 * k + 2048

theorem retained_frames (l u k : Nat) (_valid : l ≤ u) :
    (l / 1024 ≤ k ∧ k < (u + 1) / 1024 ↔ l ≤ halfEnd k ∧ halfEnd k ≤ u) ∧
    (l ≤ halfEnd k ∧ halfEnd k ≤ u → intersects l u k) ∧
    ((¬ ∃ j, l ≤ halfEnd j ∧ halfEnd j ≤ u) ↔ u < halfEnd (l / 1024)) ∧
    (intersects l u k ↔ l / 1024 - 1 ≤ k ∧ k < u / 1024 + 1) := by
  unfold halfEnd intersects
  refine ⟨by omega, by omega, ⟨?_, ?_⟩, by omega⟩
  · intro empty
    apply Classical.byContradiction
    intro le
    exact empty ⟨l / 1024, by omega, by omega⟩
  · rintro small ⟨j, lo, hi⟩
    omega

/-- With no activity trimming, every physical sample lies in a scheduled
    window when the clip spans at least one hop. This says nothing about gain. -/
theorem full_clip_schedule (samples frame : Nat) (enough : 1024 ≤ samples) :
    (frame < samples / 1024 ↔ halfEnd frame < samples) ∧
    0 < samples / 1024 ∧
    ∀ i, i < samples → ∃ j, j < samples / 1024 ∧ 1024 * j ≤ i ∧ i < 1024 * j + 2048 := by
  unfold halfEnd
  refine ⟨by omega, by omega, ?_⟩
  intro i hi
  by_cases h : i / 1024 < samples / 1024
  · exact ⟨i / 1024, h, by omega, by omega⟩
  · exact ⟨samples / 1024 - 1, by omega, by omega, by omega⟩

theorem frame_displacement (left right : Option Nat) (hist paper upper : Nat)
    (h : McGillBlock.onset left right = some hist)
    (p : McGillBlock.paperOnset left right = some paper) (_valid : hist ≤ upper) :
    paper / 1024 - 1 ≤ hist / 1024 ∧
    hist / 1024 ≤ (paper / 1024 - 1) + 3 ∧
    (upper + 1) / 1024 ≤ upper / 1024 + 1 ∧
    upper / 1024 + 1 ≤ (upper + 1) / 1024 + 1 ∧
    (∀ k, hist ≤ halfEnd k ∧ halfEnd k ≤ upper → intersects paper upper k) := by
  have delay := McGillBlock.onset_delay left right hist paper h p
  unfold halfEnd intersects
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro k cond
  omega

/-- Scaled probabilities and error radii in a shared integer unit, with half
the common denominator as threshold. Equality is a miss. -/
def classify (lo hi half : Int) : Option Bool :=
  if half < lo then some true else if hi ≤ half then some false else none

theorem detection_margin (exactValue binary error half : Int)
    (err : exactValue - error ≤ binary ∧ binary ≤ exactValue + error) :
    (half < exactValue - error ∨ exactValue + error ≤ half →
      (half < exactValue ↔ half < binary)) ∧
    (classify (exactValue - error) (exactValue + error) half = none ↔
      exactValue - error ≤ half ∧ half < exactValue + error) ∧
    (classify (exactValue - error) (exactValue + error) half = some (decide (half < binary)) ∨
      classify (exactValue - error) (exactValue + error) half = none) := by
  unfold classify
  split <;> simp <;> omega

/-- A finite encoding has a sign and a magnitude below the sign bit.
The signed rank counts negative encodings backwards, including -0. -/
def signedRank (negative : Bool) (mag : Int) : Int :=
  if negative then -1 - mag else mag

def biasedRank (sign : Int) (negative : Bool) (mag : Int) : Int :=
  if negative then 2 * sign - 1 - (sign + mag) else sign + mag

def earlier (a b : Bool) (x y : Int) : Prop :=
  if a then (if b then y < x else True) else (if b then False else x < y)

theorem ulp_order (sign x y : Int) (a b : Bool)
    (hx : 0 ≤ x ∧ x < sign) (hy : 0 ≤ y ∧ y < sign) :
    (earlier a b x y ↔ signedRank a x < signedRank b y) ∧
    (earlier a b x y ↔ biasedRank sign a x < biasedRank sign b y) ∧
    biasedRank sign a x - biasedRank sign b y = signedRank a x - signedRank b y ∧
    signedRank true 1 + 1 = signedRank true 0 ∧
    signedRank true 0 + 1 = signedRank false 0 ∧
    signedRank false 0 + 1 = signedRank false 1 := by
  cases a <;> cases b <;> simp [signedRank, biasedRank, earlier] <;> omega

theorem int64_span (low high : Int)
    (bounds : -9223372036854775808 ≤ low ∧ low ≤ high ∧ high ≤ 9223372036854775807) :
    0 ≤ high - low ∧ high - low ≤ 18446744073709551615 ∧
    (high - low = 18446744073709551615 ↔
      low = -9223372036854775808 ∧ high = 9223372036854775807) ∧
    (9223372036854775807 : Int) - (-9223372036854775808) = 2 ^ 64 - 1 := by
  refine ⟨by omega, by omega, by omega, by decide⟩

theorem accumulator_range (a b : Int)
    (ha : -1074 ≤ a ∧ a ≤ 1023) (hb : -1074 ≤ b ∧ b ≤ 1023) :
    -2148 ≤ a + b ∧ a + b + 1 < 2048 ∧
    a + b + 1 + 155 < -2148 + 68 * 64 - 1 ∧
    (-2148 : Int) + 68 * 64 - 1 = 2203 := by omega


/-- Each pair gives closed lower and upper endpoints. The series variable
is (x-1)/(x+1) after inversion of arguments below one. -/
abbrev Box := Rat × Rat

def refines (inner outer : Box) : Prop :=
  outer.1 ≤ inner.1 ∧ inner.1 ≤ inner.2 ∧ inner.2 ≤ outer.2

def oddIndex (n : Nat) : Rat := ((2*n+1 : Nat) : Rat)
def term (t : Rat) (n : Nat) := 2 * t ^ (2*n+1) / oddIndex n
def series (t : Rat) (n : Nat) :=
  (List.range n).foldl (fun total j => total + term t j) 0
def lnBox (t : Rat) (n : Nat) : Box :=
  (series t n, series t n + 2 * t ^ (2*n+1) / (oddIndex n * (1 - t*t)))

theorem quotient_order (a b c d : Rat)
    (ha : 0 ≤ a) (hab : a ≤ b) (hc : 0 < c) (hcd : c ≤ d) :
    a / d ≤ b / c := by
  have hd : 0 < d := by grind
  have hap : 0 ≤ a / d := by
    rw [Rat.div_def]
    exact Rat.mul_nonneg ha (Rat.le_of_lt (Rat.inv_pos.mpr hd))
  apply Rat.le_of_mul_le_mul_right _ hc
  rw [Rat.div_mul_cancel (Rat.ne_of_gt hc)]
  have bound := Rat.mul_le_mul_of_nonneg_left hcd hap
  rw [Rat.div_mul_cancel (Rat.ne_of_gt hd)] at bound
  exact Rat.le_trans bound hab

theorem series_step (t : Rat) (n : Nat) (ht : 0 ≤ t) (lt : t < 1) :
    0 ≤ (lnBox t n).1 ∧ (lnBox t n).1 ≤ (lnBox t n).2 ∧
    (lnBox t n).1 ≤ (lnBox t (n+1)).1 ∧ (lnBox t (n+1)).2 ≤ (lnBox t n).2 := by
  have sq : t*t < 1 := by
    have m := Rat.mul_le_mul_of_nonneg_left (Rat.le_of_lt lt) ht
    rw [Rat.mul_one] at m
    grind
  have rem : 0 < 1 - t*t := (Rat.lt_iff_sub_pos _ _).mp sq
  have pos (i : Nat) : 0 < oddIndex i := Rat.natCast_lt_natCast.mpr (show 0 < 2*i+1 by omega)
  have num (i : Nat) : 0 ≤ 2 * t ^ (2*i+1) :=
    Rat.mul_nonneg (by decide) (Rat.pow_nonneg ht)
  have tpos (i : Nat) : 0 ≤ term t i := by
    unfold term
    rw [Rat.div_def]
    exact Rat.mul_nonneg (num i) (Rat.le_of_lt (Rat.inv_pos.mpr (pos i)))
  have succ (i : Nat) : series t (i+1) = series t i + term t i := by
    simp [series, List.range_succ]
  have sumpos (i : Nat) : 0 ≤ series t i := by
    induction i with
    | zero => exact Rat.le_refl
    | succ j ih =>
      rw [succ]
      exact Rat.le_trans ih (by simpa only [Rat.add_zero] using (Rat.add_le_add_left (c := series t j)).mpr (tpos j))
  unfold lnBox
  dsimp only
  rw [succ, Rat.add_assoc]
  refine ⟨sumpos n, ?_, ?_, Rat.add_le_add_left.mpr ?_⟩
  · rw [Rat.div_def]
    have tail := Rat.mul_nonneg (num n) (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.mul_pos (pos n) rem)))
    simpa only [Rat.add_zero] using (Rat.add_le_add_left (c := series t n)).mpr tail
  · simpa only [Rat.add_zero] using (Rat.add_le_add_left (c := series t n)).mpr (tpos n)
  · have denom := Rat.mul_pos (pos n) rem
    have shift := quotient_order _ _ _ _ (num (n+1)) Rat.le_refl denom
      (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr
        (show 2*n+1 ≤ 2*(n+1)+1 by omega)) (Rat.le_of_lt rem))
    apply Rat.le_of_mul_le_mul_right _ denom
    rw [Rat.add_mul, Rat.div_mul_cancel (Rat.ne_of_gt denom), ← Rat.mul_assoc,
        term, Rat.div_mul_cancel (Rat.ne_of_gt (pos n))]
    have rel := Rat.mul_le_mul_of_nonneg_right shift (Rat.le_of_lt denom)
    rw [Rat.div_mul_cancel (Rat.ne_of_gt denom)] at rel
    have raisePow : 2 * t ^ (2*(n+1)+1) = 2 * t ^ (2*n+1) * (t*t) := by
      rw [show 2*(n+1)+1 = (2*n+1)+1+1 by omega, Rat.pow_succ, Rat.pow_succ,
        Rat.mul_assoc, Rat.mul_assoc]
    have bound : 2 * t ^ (2*(n+1)+1) / (oddIndex (n+1) * (1 - t*t)) *
        (oddIndex n * (1 - t*t)) ≤ 2 * t ^ (2*n+1) * (t*t) := by
      rw [← raisePow]
      exact rel
    rw [Rat.sub_eq_add_neg] at bound
    rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_one, Rat.mul_neg]
    exact Rat.le_trans (Rat.add_le_add_left.mpr bound) (by
      rw [Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero]; exact Rat.le_refl)

theorem series_bounds (t : Rat) (n m : Nat) (h : n ≤ m) (ht : 0 ≤ t) (lt : t < 1) :
    0 ≤ (lnBox t n).1 ∧ refines (lnBox t m) (lnBox t n) := by
  have s := series_step t n ht lt
  induction h with
  | refl => exact ⟨s.1, Rat.le_refl, s.2.1, Rat.le_refl⟩
  | @step i _ ih =>
    have r := series_step t i ht lt
    exact ⟨s.1, Rat.le_trans ih.2.1 r.2.2.1, (series_step t (i+1) ht lt).2.1,
           Rat.le_trans r.2.2.2 ih.2.2.2⟩

def variableOf (x : Rat) : Rat :=
  let y := if x < 1 then 1 / x else x
  (y - 1) / (y + 1)

theorem variable_range (x : Rat) (hx : 0 < x) :
    0 ≤ variableOf x ∧ variableOf x < 1 := by
  let y := if x < 1 then 1 / x else x
  have h : 1 ≤ y := by
    unfold y
    split
    · apply Rat.le_of_mul_le_mul_right _ hx
      rw [Rat.div_mul_cancel (Rat.ne_of_gt hx), Rat.one_mul]
      grind
    · grind
  have hp : 0 < y + 1 := by grind
  change 0 ≤ (y - 1) / (y + 1) ∧ (y - 1) / (y + 1) < 1
  constructor
  · rw [Rat.div_def]
    exact Rat.mul_nonneg (by grind) (Rat.le_of_lt (Rat.inv_pos.mpr hp))
  · rw [Rat.div_lt_iff hp, Rat.one_mul]
    grind

def ratioBox (invert : Bool) (a b : Box) : Box :=
  if invert then (-(a.2 / b.1), -(a.1 / b.2)) else (a.1 / b.2, a.2 / b.1)

def log10Bounds (x : Rat) (extra : Nat) : Box :=
  ratioBox (decide (x < 1)) (lnBox (variableOf x) (extra+1)) (lnBox (variableOf 10) (extra+1))

def logApprox (x : Rat) (extra : Nat) : Rat :=
  let q := series (variableOf x) (extra+1) / series (variableOf 10) (extra+1)
  if x < 1 then -q else q

theorem log_refines (x : Rat) (n m : Nat) (hx : 0 < x) (hm : n ≤ m) :
    refines (log10Bounds x m) (log10Bounds x n) ∧
    (log10Bounds x m).1 ≤ logApprox x m ∧ logApprox x m ≤ (log10Bounds x m).2 := by
  have tx := variable_range x hx
  have b := variable_range 10 (by decide)
  have hx' := series_bounds (variableOf x) (n+1) (m+1) (by omega) tx.1 tx.2
  have hb := (series_bounds (variableOf 10) (n+1) (m+1) (by omega) b.1 b.2).2
  have first := (series_bounds (variableOf 10) 1 (n+1) (by omega) b.1 b.2).2.1
  have pos : 0 < (lnBox (variableOf 10) (n+1)).1 := by
    have f : 0 < (lnBox (variableOf 10) 1).1 := by decide +kernel
    exact Rat.not_le.mp (fun no => (Rat.not_le.mpr f) (Rat.le_trans first no))
  have pos' := Rat.not_le.mp (fun no => (Rat.not_le.mpr pos) (Rat.le_trans hb.1 no))
  have nonneg := Rat.le_trans hx'.1 hx'.2.1
  have nonneg' := Rat.le_trans nonneg hx'.2.2.1
  have low := quotient_order _ _ _ _ hx'.1 hx'.2.1
    (Rat.not_le.mp (fun no => (Rat.not_le.mpr pos') (Rat.le_trans hb.2.1 no))) hb.2.2
  have high := quotient_order _ _ _ _ nonneg' hx'.2.2.2 pos hb.1
  have above := quotient_order _ _ _ _ nonneg Rat.le_refl pos' hb.2.1
  have below := quotient_order _ _ _ _ nonneg hx'.2.2.1 pos' Rat.le_refl
  have mid := Rat.le_trans above below
  by_cases inv : x < 1
  · simp only [log10Bounds, ratioBox, logApprox, inv, decide_true, ite_true]
    exact ⟨⟨Rat.neg_le_neg high, Rat.neg_le_neg mid, Rat.neg_le_neg low⟩,
           Rat.neg_le_neg below, Rat.neg_le_neg above⟩
  · simp only [log10Bounds, ratioBox, logApprox, inv, decide_false, Bool.false_eq_true, ite_false]
    exact ⟨⟨low, mid, high⟩, above, below⟩

def rawScore (x d : Rat) : Rat :=
  let t := -282/10000 * x - 8628/10000
  561345/10000 / (1+t*t) - 271451/10000*d + 863515/10000

def clip (x : Rat) : Rat := if x < 0 then 0 else if 100 < x then 100 else x
def rawBox (x : Rat) (d : Box) : Box := (rawScore x d.2, rawScore x d.1)
def clipBox (b : Box) : Box := (clip b.1, clip b.2)

theorem score_order (x a b : Rat) (h : a ≤ b) :
    rawScore x b ≤ rawScore x a ∧ clip a ≤ clip b := by
  constructor
  · unfold rawScore
    dsimp only
    apply Rat.add_le_add_right.mpr
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg _ (271451/10000*a)]
    exact Rat.add_le_add_left.mpr (Rat.neg_le_neg
      (Rat.mul_le_mul_of_nonneg_left h (by decide +kernel)))
  · unfold clip
    split <;> split <;> grind

theorem score_refines (x : Rat) (a b : Box) (h : refines a b) :
    refines (rawBox x a) (rawBox x b) ∧
    refines (clipBox (rawBox x a)) (clipBox (rawBox x b)) := by
  have l := (score_order x _ _ h.2.2).1
  have m := (score_order x _ _ h.2.1).1
  have u := (score_order x _ _ h.1).1
  exact ⟨⟨l,m,u⟩, (score_order x _ _ l).2, (score_order x _ _ m).2, (score_order x _ _ u).2⟩

/-- One scalar convention for a real limit, expressed by strict separation
from rational test points. We need neither decidable equality nor a rounded
evaluator on the target type. -/
def Limit {R : Type} [LE R] (embed : Rat → R) (a : Nat → Rat) (v : R) : Prop :=
  (∀ q, ¬ embed q ≤ v → ∃ n, ∀ i, n ≤ i → a i < q) ∧
  (∀ q, ¬ v ≤ embed q → ∃ n, ∀ i, n ≤ i → q < a i)

theorem closed_limit {R : Type} [LE R] (embed : Rat → R) (a : Nat → Rat) (v : R) (b : Box)
    (limit : Limit embed a v) (n : Nat) (late : ∀ i, n ≤ i → b.1 ≤ a i ∧ a i ≤ b.2) :
    embed b.1 ≤ v ∧ v ≤ embed b.2 := by
  constructor
  · apply Classical.byContradiction
    intro h
    obtain ⟨j, below⟩ := limit.1 b.1 h
    exact (Rat.not_lt.mpr (late (max j n) (Nat.le_max_right j n)).1)
      (below _ (Nat.le_max_left j n))
  · apply Classical.byContradiction
    intro h
    obtain ⟨j, above⟩ := limit.2 b.2 h
    exact (Rat.not_lt.mpr (late (max j n) (Nat.le_max_right j n)).2)
      (above _ (Nat.le_max_left j n))

/-- The real interpretation supplies convergence of the signed quotient
of the two atanh series, and continuity of calibration and clipping.
No hypothesis states any error estimate or interval membership. -/
theorem score_bounds {R : Type} [LE R] (embed : Rat → R) (arg x : Rat) (extra : Nat)
    (logValue raw clipped : R) (positive : 0 < arg)
    (logLaw : Limit embed (logApprox arg) logValue)
    (rawLaw : Limit embed (fun i => rawScore x (logApprox arg i)) raw)
    (clipLaw : Limit embed (fun i => clip (rawScore x (logApprox arg i))) clipped) :
    let d := log10Bounds arg extra
    let b := rawBox x d
    (embed d.1 ≤ logValue ∧ logValue ≤ embed d.2) ∧
    (embed b.1 ≤ raw ∧ raw ≤ embed b.2) ∧
    (embed (clip b.1) ≤ clipped ∧ clipped ≤ embed (clip b.2)) := by
  have enclosure (i : Nat) (hi : extra ≤ i) :
      (log10Bounds arg extra).1 ≤ logApprox arg i ∧ logApprox arg i ≤ (log10Bounds arg extra).2 := by
    have r := log_refines arg extra i positive hi
    exact ⟨Rat.le_trans r.1.1 r.2.1, Rat.le_trans r.2.2 r.1.2.2⟩
  have scores (i : Nat) (hi : extra ≤ i) :=
    score_refines x (logApprox arg i, logApprox arg i) (log10Bounds arg extra)
      ⟨(enclosure i hi).1, Rat.le_refl, (enclosure i hi).2⟩
  exact ⟨closed_limit _ _ _ _ logLaw extra enclosure,
         closed_limit _ _ _ (rawBox x (log10Bounds arg extra)) rawLaw extra
           (fun i h => ⟨(scores i h).1.1, (scores i h).1.2.2⟩),
         closed_limit _ _ _ (clipBox (rawBox x (log10Bounds arg extra))) clipLaw extra
           (fun i h => ⟨(scores i h).2.1, (scores i h).2.2.2⟩)⟩

theorem rounding_bin {R : Type} [LE R] (embed : Rat → R) (round : R → Int)
    (v : R) (answer : Int) (lo hi l u : Rat)
    (trans : ∀ a b c : R, a ≤ b → b ≤ c → a ≤ c)
    (mono : ∀ a b, a ≤ b → embed a ≤ embed b)
    (bin : ∀ z, embed lo ≤ z → z ≤ embed hi → round z = answer)
    (inside : lo ≤ l ∧ u ≤ hi) (enclosed : embed l ≤ v ∧ v ≤ embed u) :
    round v = answer :=
  bin v (trans _ _ _ (mono _ _ inside.1) enclosed.1)
        (trans _ _ _ enclosed.2 (mono _ _ inside.2))

/-- We require the usual full-turn cosine and arithmetic laws at the two
Hann endpoints of the archived spectrum interface. -/
theorem window_endpoints {R : Type} (zero one scale : R) (mul sub : R → R → R)
    (cosTurns : Nat → Nat → R) (cosZero : cosTurns 0 2047 = one)
    (cancel : sub one one = zero) (left : ∀ x, mul zero x = zero)
    (right : ∀ x, mul x zero = zero) (x : Nat → R) (n k : Nat)
    (endpt : k = 0 ∨ k = 2047) :
    mul (mul scale (sub one (cosTurns (k % 2047) 2047))) (x (1024*n+k)) = zero := by
  have eq : k % 2047 = 0 := by omega
  rw [eq, cosZero, cancel, right, left]

end Verification

namespace SpectralPower

theorem polarity_invariant {R : Type} [Neg R] [Mul R] [Add R]
    (left : ∀ x y : R, (-x) * y = -(x * y))
    (right : ∀ x y : R, x * (-y) = -(x * y))
    (cancel : ∀ x : R, -(-x) = x) (re im : R) :
    (-re) * (-re) + (-im) * (-im) = re * re + im * im := by
  have same (x : R) : (-x) * (-x) = x * x :=
    (right (-x) x).trans ((congrArg (fun z : R => -z) (left x x)).trans (cancel (x * x)))
  rw [same re, same im]

end SpectralPower

namespace ScoreDistance

theorem symmetric_quadratic_form (d01 d02 d12 : Int) :
    1 * (0 * 1 + d01 * (-2) + d02 * 1) +
    (-2) * (d01 * 1 + 0 * (-2) + d12 * 1) +
    1 * (d02 * 1 + d12 * (-2) + 0 * 1) =
    2 * d02 - 4 * d01 - 4 * d12 := by
  omega

end ScoreDistance

namespace GradientBranch

theorem spectral_power (ar ai br bi u v : Rat) (unit : u*u + v*v = 1) :
    (ar + br)*(ar - br) + (ai + bi)*(ai - bi) =
      (ar*ar + ai*ai) - (br*br + bi*bi) ∧
    (u*ar + v*ai)*(u*ar + v*ai) + (v*ar - u*ai)*(v*ar - u*ai) =
      ar*ar + ai*ai := by
  have unitScaled := congrArg (fun z => z*(ar*ar + ai*ai)) unit
  grind

theorem temporal_gap (r f previous current : Rat) (pos : 0 < r) :
    r*f + (1-r)*current - current = r*((f-previous) - (current-previous)) ∧
    (f < previous → current = previous → r*f + (1-r)*current < current) := by
  have mono := fun (less : f < previous) => Rat.mul_lt_mul_of_pos_left less pos
  grind

theorem modulation_difference (k c d x y : Rat) (hx : 0 < x) (hy : 0 < y) :
    (k*d/y - k*c/x)*(x*y) = k*((d-c)*x - c*(y-x)) := by
  have ref := congrArg (fun z => z*y)
    (show k*c/x*x = k*c from Rat.div_mul_cancel (Rat.ne_of_gt hx))
  have test := congrArg (fun z => z*x)
    (show k*d/y*y = k*d from Rat.div_mul_cancel (Rat.ne_of_gt hy))
  grind

end GradientBranch
