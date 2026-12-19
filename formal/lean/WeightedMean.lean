import Std

/-!
Exact rational weighted-mean, weight-gradient, and weight-tangent JVP theorems
for the companion verifier claim of `turian/torch2fmodel#479` (`verify2fmodel#354`).

Every finite IEEE-754 binary64 operand (including subnormal weights such as
`3 * 2^-1074` and non-dyadic values such as `25.6 = 128/5`) is an exact rational
number `num / den` with positive integer denominator `den > 0`. Modeling exact
rational arithmetic over `Int` with cross-multiplied equivalence `Frac.eqv`, we
prove that:

- for any slice with nonnegative weights and at least one strictly positive
  weight, the total weight is strictly positive (`weightSum_pos`);
- for any constant slice `x_i = c` with positive total weight `W > 0`, the exact
  weighted mean equals `c` (`constant_weightedMean`), every weight-gradient
  entry `(x_i - μ) / W` is identically `0` (`constant_weightGrad_zero`), and the
  first-order weight-tangent JVP `(∑ dw_i * (x_i - μ)) / W` is identically `0`
  (`constant_jvpWeight_zero`), specializing directly to single-observation
  slices (`single_observation_mean_and_zero_deriv`);
- for symmetric opposing observations `x_1 = c - d`, `x_2 = c + d` with equal
  positive weights `w_1 = w_2 = w > 0` and equal tangents `dw_1 = dw_2 = dw`,
  the exact weighted mean is `c` and the exact first-order weight-tangent JVP
  vanishes identically (`canceling_opposing_jvp_zero`).
-/
namespace WeightedMean

private theorem int_mul_pos {a b : Int} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n =>
      have hmn : 0 < m * n := Nat.mul_pos (by omega) (by omega)
      change (0 : Int) < Int.ofNat (m * n)
      omega
    | negSucc _ => omega
  | negSucc _ => omega

private theorem int_mul_nonneg_of_pos {a b : Int} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a * b := by
  by_cases hz : a = 0
  · rw [hz, Int.zero_mul]
    omega
  · have hpos := int_mul_pos (by omega : 0 < a) hb
    omega

private theorem int_mul_left_comm (a b c : Int) : a * (b * c) = b * (a * c) := by
  rw [← Int.mul_assoc, Int.mul_comm a b, Int.mul_assoc]

private theorem int_mul_right_cancel {a b k : Int} (hk : 0 < k) (h : a * k = b * k) : a = b := by
  have hsub : (a - b) * k = 0 := by
    rw [Int.sub_mul, h, Int.sub_self]
  by_cases hgt : 0 < a - b
  · have hpos := int_mul_pos hgt hk
    omega
  · by_cases hlt : a - b < 0
    · have hneg : 0 < -(a - b) := by omega
      have hpos := int_mul_pos hneg hk
      rw [Int.neg_mul, hsub] at hpos
      omega
    · omega

/-- Exact rational quantity `num / den` with positive integer denominator `den > 0`. -/
structure Frac where
  num : Int
  den : Int
  den_pos : 0 < den

def Frac.zero : Frac := ⟨0, 1, by omega⟩

/-- Exact rational equivalence `a.num / a.den = b.num / b.den` by cross-multiplication. -/
def Frac.eqv (a b : Frac) : Prop :=
  a.num * b.den = b.num * a.den

def Frac.add (a b : Frac) : Frac :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, int_mul_pos a.den_pos b.den_pos⟩

def Frac.sub (a b : Frac) : Frac :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, int_mul_pos a.den_pos b.den_pos⟩

def Frac.mul (a b : Frac) : Frac :=
  ⟨a.num * b.num, a.den * b.den, int_mul_pos a.den_pos b.den_pos⟩

/-- Exact quotient `a / b` when `b` is strictly positive (`0 < b.num`). -/
def Frac.divPos (a b : Frac) (hb : 0 < b.num) : Frac :=
  ⟨a.num * b.den, a.den * b.num, int_mul_pos a.den_pos hb⟩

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
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
    _ = (b.num * a.den) * c.den := by rw [hab]
    _ = (b.num * c.den) * a.den := by
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
    _ = (c.num * b.den) * a.den := by rw [hbc]
    _ = (c.num * a.den) * b.den := by
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]

private theorem add_eqv {a a' b b' : Frac} (ha : Frac.eqv a a') (hb : Frac.eqv b b') :
    Frac.eqv (Frac.add a b) (Frac.add a' b') := by
  unfold Frac.eqv Frac.add at ha hb ⊢
  have h1 : (a.num * b.den) * (a'.den * b'.den) = (a'.num * b'.den) * (a.den * b.den) := by
    calc
      (a.num * b.den) * (a'.den * b'.den) = (a.num * a'.den) * (b.den * b'.den) := by
        simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
      _ = (a'.num * a.den) * (b.den * b'.den) := by rw [ha]
      _ = (a'.num * b'.den) * (a.den * b.den) := by
        simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
  have h2 : (b.num * a.den) * (a'.den * b'.den) = (b'.num * a'.den) * (a.den * b.den) := by
    calc
      (b.num * a.den) * (a'.den * b'.den) = (b.num * b'.den) * (a.den * a'.den) := by
        simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
      _ = (b'.num * b.den) * (a.den * a'.den) := by rw [hb]
      _ = (b'.num * a'.den) * (a.den * b.den) := by
        simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
  rw [Int.add_mul, Int.add_mul, h1, h2]

private theorem add_zero_eqv (a : Frac) : Frac.eqv (Frac.add a Frac.zero) a := by
  unfold Frac.eqv Frac.add Frac.zero
  simp only [Int.mul_one, Int.zero_mul, Int.add_zero]

private theorem sub_eqv_right (x : Frac) {a b : Frac} (h : Frac.eqv a b) :
    Frac.eqv (Frac.sub x a) (Frac.sub x b) := by
  unfold Frac.eqv Frac.sub at h ⊢
  have h1 : (x.num * a.den) * (x.den * b.den) = (x.num * b.den) * (x.den * a.den) := by
    simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
  have h2 : (a.num * x.den) * (x.den * b.den) = (b.num * x.den) * (x.den * a.den) := by
    calc
      (a.num * x.den) * (x.den * b.den) = (a.num * b.den) * (x.den * x.den) := by
        simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
      _ = (b.num * a.den) * (x.den * x.den) := by rw [h]
      _ = (b.num * x.den) * (x.den * a.den) := by
        simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
  rw [Int.sub_mul, Int.sub_mul, h1, h2]

private theorem mul_eqv_right (w : Frac) {a b : Frac} (h : Frac.eqv a b) :
    Frac.eqv (Frac.mul w a) (Frac.mul w b) := by
  unfold Frac.eqv Frac.mul at h ⊢
  calc
    (w.num * a.num) * (w.den * b.den) = (w.num * w.den) * (a.num * b.den) := by
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
    _ = (w.num * w.den) * (b.num * a.den) := by rw [h]
    _ = (w.num * b.num) * (w.den * a.den) := by
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]

private theorem mul_add_eqv (a b c : Frac) :
    Frac.eqv (Frac.add (Frac.mul a c) (Frac.mul b c)) (Frac.mul (Frac.add a b) c) := by
  unfold Frac.eqv Frac.add Frac.mul
  simp only [Int.add_mul, Int.mul_add, Int.mul_assoc, int_mul_left_comm, Int.mul_comm]

private theorem mul_add_left_eqv (w a b : Frac) :
    Frac.eqv (Frac.add (Frac.mul w a) (Frac.mul w b)) (Frac.mul w (Frac.add a b)) := by
  unfold Frac.eqv Frac.add Frac.mul
  simp only [Int.add_mul, Int.mul_add, Int.mul_assoc, int_mul_left_comm, Int.mul_comm]

private theorem divPos_eqv_left {a b totalW : Frac} (h : Frac.eqv a b) (hW : Frac.pos totalW) :
    Frac.eqv (Frac.divPos a totalW hW) (Frac.divPos b totalW hW) := by
  unfold Frac.eqv Frac.divPos at h ⊢
  calc
    (a.num * totalW.den) * (b.den * totalW.num) = (a.num * b.den) * (totalW.den * totalW.num) := by
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
    _ = (b.num * a.den) * (totalW.den * totalW.num) := by rw [h]
    _ = (b.num * totalW.den) * (a.den * totalW.num) := by
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]

private theorem divPos_eqv_of_mul_eqv {num totalW c : Frac} (hW : Frac.pos totalW)
    (h : Frac.eqv num (Frac.mul totalW c)) :
    Frac.eqv (Frac.divPos num totalW hW) c := by
  unfold Frac.divPos Frac.eqv
  unfold Frac.eqv Frac.mul at h
  calc
    (num.num * totalW.den) * c.den = num.num * (totalW.den * c.den) := by rw [Int.mul_assoc]
    _ = (totalW.num * c.num) * num.den := h
    _ = c.num * (num.den * totalW.num) := by
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]

/-- Total weight `W = ∑ w_i` for a slice of `(x_i, w_i)` observations. -/
def weightSum : List (Frac × Frac) → Frac
  | [] => Frac.zero
  | (_, w) :: rest => Frac.add w (weightSum rest)

/-- Weighted numerator `∑ w_i * x_i` for a slice of `(x_i, w_i)` observations. -/
def weightedNum : List (Frac × Frac) → Frac
  | [] => Frac.zero
  | (x, w) :: rest => Frac.add (Frac.mul w x) (weightedNum rest)

/-- Exact weighted mean `(∑ w_i * x_i) / W` when total weight `W > 0`. -/
def weightedMean (obs : List (Frac × Frac)) (hW : Frac.pos (weightSum obs)) : Frac :=
  Frac.divPos (weightedNum obs) (weightSum obs) hW

/-- Exact weight-gradient entry `(x_i - mean) / W` when `W > 0`. -/
def weightGrad (x mean totalW : Frac) (hW : Frac.pos totalW) : Frac :=
  Frac.divPos (Frac.sub x mean) totalW hW

/-- Numerator `∑ dw_i * (x_i - mean)` of the weight-tangent JVP. -/
def jvpWeightNum : List (Frac × Frac) → Frac → Frac
  | [], _ => Frac.zero
  | (x, dw) :: rest, mean => Frac.add (Frac.mul dw (Frac.sub x mean)) (jvpWeightNum rest mean)

/-- First-order JVP weight-tangent term `(∑ dw_i * (x_i - mean)) / W` when `W > 0`. -/
def jvpWeight (xDw : List (Frac × Frac)) (mean totalW : Frac) (hW : Frac.pos totalW) : Frac :=
  Frac.divPos (jvpWeightNum xDw mean) totalW hW

/-- Nonnegative weights have a nonnegative total weight. -/
theorem weightSum_nonneg (obs : List (Frac × Frac)) (hnn : ∀ p ∈ obs, Frac.nonneg p.2) :
    Frac.nonneg (weightSum obs) := by
  induction obs with
  | nil =>
    unfold weightSum Frac.nonneg Frac.zero
    omega
  | cons p rest ih =>
    rcases p with ⟨x, w⟩
    have hw : 0 ≤ w.num := hnn (x, w) (List.Mem.head rest)
    have hr : 0 ≤ (weightSum rest).num := ih (fun q hq => hnn q (List.Mem.tail _ hq))
    unfold weightSum Frac.nonneg Frac.add
    have h1 := int_mul_nonneg_of_pos hw (weightSum rest).den_pos
    have h2 := int_mul_nonneg_of_pos hr w.den_pos
    omega

/-- Nonnegative weights with at least one positive weight have positive total weight. -/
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
    unfold weightSum Frac.pos Frac.add
    rcases hex with ⟨q, hq, hqpos⟩
    cases hq with
    | head =>
      have h1 := int_mul_pos hqpos (weightSum rest).den_pos
      have h2 := int_mul_nonneg_of_pos hr w.den_pos
      omega
    | tail _ hqrest =>
      have h1 := int_mul_nonneg_of_pos hw (weightSum rest).den_pos
      have h2 := int_mul_pos (ih hrest_nn ⟨q, hqrest, hqpos⟩) w.den_pos
      omega

/-- For any constant slice `x_i = c`, the weighted numerator equals `(∑ w_i) * c`. -/
theorem constant_weightedNum (obs : List (Frac × Frac)) (c : Frac)
    (hconst : ∀ p ∈ obs, Frac.eqv p.1 c) :
    Frac.eqv (weightedNum obs) (Frac.mul (weightSum obs) c) := by
  induction obs with
  | nil =>
    unfold weightedNum weightSum Frac.eqv Frac.mul Frac.zero
    simp only [Int.zero_mul, Int.mul_zero]
  | cons p rest ih =>
    rcases p with ⟨x, w⟩
    have hx : Frac.eqv x c := hconst (x, w) (List.Mem.head rest)
    have hrest := ih (fun q hq => hconst q (List.Mem.tail _ hq))
    unfold weightedNum weightSum
    exact eqv_trans (add_eqv (mul_eqv_right w hx) hrest) (mul_add_eqv w (weightSum rest) c)

/-- For any constant slice `x_i = c` with positive total weight `W > 0`, the exact
weighted mean `(∑ w_i * c) / W` equals `c`. -/
theorem constant_weightedMean (obs : List (Frac × Frac)) (c : Frac)
    (hconst : ∀ p ∈ obs, Frac.eqv p.1 c) (hW : Frac.pos (weightSum obs)) :
    Frac.eqv (weightedMean obs hW) c :=
  divPos_eqv_of_mul_eqv hW (constant_weightedNum obs c hconst)

/-- For any constant slice `x_i = c` with positive total weight `W > 0`, every
weight-gradient entry `(x - μ) / W` for `x = c` is identically zero. -/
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

/-- For any constant slice `x_i = c` with positive total weight `W > 0`, the
first-order weight-tangent JVP `(∑ dw_i * (x_i - μ)) / W` is identically zero. -/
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

/-- A single positive weight gives a strictly positive total weight. -/
theorem singleWeightPos (c w : Frac) (hw : Frac.pos w) : Frac.pos (weightSum [(c, w)]) := by
  dsimp only [weightSum, Frac.add, Frac.zero, Frac.pos] at hw ⊢
  omega

/-- Single-observation specialization: for any value `c`, positive weight `w > 0`,
and weight tangent `dw`, the weighted mean equals `c` and both its weight
derivative and weight-tangent JVP are identically zero. -/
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

/-- Two equal positive weights have a strictly positive total weight. -/
theorem pairSameWeightPos (x1 x2 w : Frac) (hw : Frac.pos w) :
    Frac.pos (weightSum [(x1, w), (x2, w)]) := by
  dsimp only [weightSum, Frac.add, Frac.zero, Frac.pos] at hw ⊢
  have h1 : 0 < w.num * (w.den * 1) := int_mul_pos hw (int_mul_pos w.den_pos (by omega))
  have h2 : 0 < (w.num * 1 + 0 * w.den) * w.den := int_mul_pos (by omega) w.den_pos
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
  simp only [Int.add_mul, Int.mul_assoc, int_mul_left_comm, Int.mul_comm]

private theorem opposing_jvp_num_zero (c d dw : Frac) :
    (jvpWeightNum [(Frac.sub c d, dw), (Frac.add c d, dw)] c).num = 0 := by
  dsimp only [jvpWeightNum, Frac.add, Frac.sub, Frac.mul, Frac.zero]
  have h1 : (c.num * d.den - d.num * c.den) * c.den - c.num * (c.den * d.den) =
      -(d.num * c.den * c.den) := by
    have hm : (c.num * d.den) * c.den = c.num * (c.den * d.den) := by
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
    rw [Int.sub_mul, hm]
    omega
  have h2 : (c.num * d.den + d.num * c.den) * c.den - c.num * (c.den * d.den) =
      d.num * c.den * c.den := by
    have hm : (c.num * d.den) * c.den = c.num * (c.den * d.den) := by
      simp only [Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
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

/-- Canceling opposing-terms JVP stability: for `x_1 = c - d`, `x_2 = c + d`,
equal positive weights `w_1 = w_2 = w > 0`, and equal tangents `dw_1 = dw_2 = dw`,
the exact weighted mean is `c` and the exact weight-tangent JVP vanishes identically. -/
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
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc, int_mul_left_comm, Int.mul_comm]
  have hws_step : Frac.eqv (weightSum obs) (Frac.add w w) := by
    dsimp only [obs, weightSum]
    exact add_eqv rfl (add_zero_eqv w)
  have hnum_step4 : Frac.eqv (Frac.mul (Frac.add w w) c) (Frac.mul (weightSum obs) c) := by
    have hsym := eqv_symm hws_step
    unfold Frac.eqv Frac.mul at hsym ⊢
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

#print axioms weightSum_nonneg
#print axioms weightSum_pos
#print axioms constant_weightedNum
#print axioms constant_weightedMean
#print axioms constant_weightGrad_zero
#print axioms constant_jvpWeight_zero
#print axioms singleWeightPos
#print axioms single_observation_mean_and_zero_deriv
#print axioms pairSameWeightPos
#print axioms canceling_opposing_jvp_zero

end WeightedMean
