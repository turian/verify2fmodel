import TorchLean.NN.IR.Table

def main : IO Unit := do
  match TorchLean.IR.opTableOfNames ["float16", "bfloat16", "float32", "float64", "bool",
      "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"] with
  | .error msg => throw (IO.userError msg)
  | .ok table => IO.println table.compress
