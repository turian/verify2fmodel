import GateRules
import ScannerRules
import PcmStart

open Aeneas Aeneas.Std Result

namespace FirstSlice.Window

/-- Interpret complete windows by mathematical list indices and unbounded PCM counts. -/
def hits (ch : Slice I16) (i : Nat) : Bool :=
  if h : i + 5 ≤ ch.val.length then
    PcmBounds.fiveSampleHit (ch.val[i]'(by omega)).val (ch.val[i + 1]'(by omega)).val
      (ch.val[i + 2]'(by omega)).val (ch.val[i + 3]'(by omega)).val (ch.val[i + 4]'(by omega)).val
  else false

end FirstSlice.Window

namespace FirstSlice.Historical
/-- Candidates are absolute starts of five samples wholly within [start, stop). -/
def FirstIn (ch : Slice I16) (start stop : Nat) : Option Usize → Prop
  | none => ∀ j, start ≤ j → j + 5 ≤ stop → Window.hits ch j = false
  | some k => start ≤ k.val ∧ k.val + 5 ≤ stop ∧ Window.hits ch k.val = true ∧
      ∀ j, start ≤ j → j < k.val → Window.hits ch j = false

abbrev Values (x : Option Usize) : Option Nat := x.map (fun k => k.val)

def Later : Option Usize → Option Usize → Option Nat
  | some l, some r => some (max l.val r.val)
  | some l, none => some l.val
  | none, r => Values r

def QuietBefore (ch : Slice I16) (b : Nat) : Prop :=
  ∀ j, j < b → j + 5 ≤ ch.val.length → Window.hits ch j = false

def Cursor (l r : Slice I16) (b : Usize) : Prop :=
  b.val % 2044 = 0 ∧ b.val ≤ l.val.length ∧ QuietBefore l b.val ∧ QuietBefore r b.val

def BlockReport (l r : Slice I16) : pcm_start.McGillStart → Prop
  | .ZeroSentinel => QuietBefore l l.val.length ∧ QuietBefore r r.val.length
  | .Hit s b al ar =>
    Cursor l r b ∧ b.val < l.val.length ∧
    FirstIn l b.val (min (b.val + 2048) l.val.length) al ∧
    FirstIn r b.val (min (b.val + 2048) l.val.length) ar ∧
    Later al ar = some s.sample.val ∧ s.frame.val = s.sample.val / 1024

def Qualifies (ch : Slice I16) (i : Nat) : Prop :=
  i + 5 ≤ ch.val.length ∧ Window.hits ch i = true

def Observed : pcm_start.McGillStart → Option Nat
  | .ZeroSentinel => none
  | .Hit s _ _ _ => some s.sample.val

theorem public_refines (l r : Slice I16) (aligned : l.len = r.len) (long : 5 ≤ l.val.length) :
    pcm_start.mcgill_start l r ⦃ out => match out with
      | .Err _ => False
      | .Ok x => ∃ firstL firstR, McGillBlock.First (Qualifies l) firstL ∧
          McGillBlock.First (Qualifies r) firstR ∧ BlockReport l r x ∧
          Observed x = McGillBlock.onset firstL firstR ∧
          ∀ k p, Observed x = some k → McGillBlock.paperOnset firstL firstR = some p →
            p ≤ k ∧ k ≤ p + 2043 ⦄ := by sorry

end FirstSlice.Historical
