import Std

/-!
Formal checked `int64` count-addition precondition and zero-count state-consistency
theorems for the `TwoFModel` stateful metric contract
(https://github.com/turian/verify2fmodel/issues/353, paired with https://github.com/turian/torch2fmodel/issues/478 and
https://github.com/turian/torch2fmodel/pull/486).

We formalize:
- `int64Max = 2^63 - 1 = 9223372036854775807`, the signed 64-bit integer ceiling;
- `checked_int64_add_precondition`: exact equivalence of `cur + inc ≤ int64Max`
  with the subtraction-guarded preconditions `cur ≤ int64Max - inc` and
  `inc ≤ int64Max - cur`, strict overflow whenever `int64Max - inc < cur`,
  overflow from `cur = int64Max` with any positive increment `inc > 0`
  (covering `update` and `forward` at `total = 2^63 - 1`), and overflow from
  self-doubling `cur = inc > int64Max / 2` (covering the 63rd self-merge at
  `total = 2^62`);
- `metric_state_consistency_preserved`: empty state `(0, 0)` satisfies
  `total = 0 → sumScaled = 0`, any positive sum with `total = 0` violates the
  invariant (preventing `+inf` instead of documented `NaN` from `compute()`),
  and combining two consistent states preserves consistency and strict count
  positivity;
- `metric_state_checked_addition_contract`: combined contract pairing the
  checked `int64` addition bounds and zero-count consistency invariant.
-/
namespace MetricState

def int64Max : Nat := 9223372036854775807

-- For validated nonnegative counts we can check the mathematical total
-- before converting to int64. Binary64 score sums are a separate check.
theorem metric_rank_prefix_bound (counts : List Nat) :
    (∀ front back : List Nat, counts = front ++ back → front.sum ≤ int64Max) ↔
      counts.sum ≤ int64Max := by
  constructor
  · intro prefixes
    exact prefixes counts [] (by simp)
  · intro bound front back split
    rw [split, List.sum_append] at bound
    omega

def stateConsistent (sumScaled total : Nat) : Prop :=
  total = 0 → sumScaled = 0

theorem checked_int64_add_precondition (cur inc : Nat)
    (hcur : cur ≤ int64Max) (hinc : inc ≤ int64Max) :
    (cur + inc ≤ int64Max ↔ cur ≤ int64Max - inc) ∧
    (cur + inc ≤ int64Max ↔ inc ≤ int64Max - cur) ∧
    (int64Max - inc < cur → int64Max < cur + inc) ∧
    (cur = int64Max → 0 < inc → int64Max < cur + inc) ∧
    (cur = inc → int64Max / 2 < cur → int64Max < cur + inc) ∧
    2 ^ 63 = int64Max + 1 := by
  have h1 : cur + inc ≤ int64Max ↔ cur ≤ int64Max - inc :=
    ⟨fun h => by omega, fun h => by omega⟩
  have h2 : cur + inc ≤ int64Max ↔ inc ≤ int64Max - cur :=
    ⟨fun h => by omega, fun h => by omega⟩
  have h3 : int64Max - inc < cur → int64Max < cur + inc := fun h => by omega
  have h4 : cur = int64Max → 0 < inc → int64Max < cur + inc := fun hEq hPos => by omega
  have h5 : cur = inc → int64Max / 2 < cur → int64Max < cur + inc := fun hEq hHalf => by omega
  exact ⟨h1, h2, h3, h4, h5, by decide⟩

theorem metric_state_consistency_preserved (s1 t1 s2 t2 : Nat)
    (h1 : stateConsistent s1 t1) (h2 : stateConsistent s2 t2) :
    stateConsistent 0 0 ∧
    (0 < s1 → ¬ stateConsistent s1 0) ∧
    ((t1 = 0 ∧ s1 = 0) ∨ 0 < t1) ∧
    stateConsistent (s1 + s2) (t1 + t2) ∧
    (0 < t1 → 0 < t1 + t2) := by
  have hzero : stateConsistent 0 0 := fun _ => rfl
  have hpos_rej : 0 < s1 → ¬ stateConsistent s1 0 := fun hs hcon => by
    have hEq := hcon rfl
    omega
  have hdich : (t1 = 0 ∧ s1 = 0) ∨ 0 < t1 := by
    by_cases ht : t1 = 0
    · exact Or.inl ⟨ht, h1 ht⟩
    · exact Or.inr (by omega)
  have hpres : stateConsistent (s1 + s2) (t1 + t2) := fun hsum => by
    have ht1 : t1 = 0 := by omega
    have ht2 : t2 = 0 := by omega
    have hs1 : s1 = 0 := h1 ht1
    have hs2 : s2 = 0 := h2 ht2
    omega
  have hmono : 0 < t1 → 0 < t1 + t2 := fun ht => by omega
  exact ⟨hzero, hpos_rej, hdich, hpres, hmono⟩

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

#print axioms checked_int64_add_precondition
#print axioms metric_state_consistency_preserved
#print axioms metric_state_checked_addition_contract
#print axioms metric_rank_prefix_bound

end MetricState
