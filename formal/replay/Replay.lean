import Model

open FirstSlice

/-- Decode a little-endian signed 16-bit PCM sample at byte offset `i`. -/
private def decodeInt16 (data : ByteArray) (i : Nat) : Int16 :=
  let raw : Int := Int.ofNat (data[i]!.toNat + 256 * data[i + 1]!.toNat)
  Int16.ofInt (if raw < 32768 then raw else raw - 65536)

private def overlaps (lo hi : Nat) (s : Int) : Bool :=
  decide (s ≤ (hi : Int) ∧ (lo : Int) < s + 2048)

private def selectFrames (enabled : Bool) (b : Option (Nat × Nat)) (available : List Int) :
    List Int :=
  if enabled then
    match b with
    | none => []
    | some (lo, hi) => available.filter (overlaps lo hi)
  else
    available

private def frameGrid (n : Nat) : List Int :=
  let count := (n + 1023) / 1024
  (-1024 : Int) :: (List.range count).map (fun k => ((1024 * k : Nat) : Int))

private def formatIntList (xs : List Int) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

def main (paths : List String) : IO Unit := do
  for path in paths do
    let data ← IO.FS.readBinFile path
    if data.size % 4 != 0 then
      throw (IO.userError s!"partial stereo pair in {path}")
    let n := data.size / 4
    let pairs := (List.range n).map fun j =>
      (decodeInt16 data (4 * j), decodeInt16 data (4 * j + 2))
    let arr := pairs.toArray
    let b := PcmBounds.bounds pairs
    let sampleAt (i : Nat) : PcmBounds.Stereo :=
      if h : i < arr.size then arr[i] else (0, 0)
    let upper := Historical.upper (fun i => (sampleAt i).1) (fun i => (sampleAt i).2) n
    if b.map Prod.snd != upper then
      throw (IO.userError s!"forward bounds and reverse upper disagree on {path}")
    let candidates := frameGrid n
    let enabled := selectFrames true b candidates
    let disabled := selectFrames false b candidates
    let bText := match b with
      | none => "null"
      | some (lo, hi) => s!"[{lo},{hi}]"
    IO.println s!"[{bText},{formatIntList enabled},{formatIntList disabled}]"
