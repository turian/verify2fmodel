"""Measure capture separately from exporting and from Lean proof checking."""
import os
from pathlib import Path
import sys
import torch

x = torch.tensor([[-40, 40, -40, 40, -40], [-41, 40, -40, 40, -40],
                  [-32768, 0, 0, 0, 0]], dtype=torch.int16)
i = x.int()
d = x.double()
sums = torch.tensor([200, 201, 32768])
cases = [
    ("abs64", torch.abs, d, d.abs()),
    ("sum64", lambda t: t.sum(-1), d.abs(), sums.double()),
    ("add32", lambda t: t + t, i, i * 2),
    ("abs32", torch.abs, i, x.long().abs().int()),
    ("sum64int", lambda t: t.sum(-1), i.abs().long(), sums),
    ("sum32promote", lambda t: t.sum(-1), i.abs(), sums),
    ("gate", lambda t: t.int().abs().unfold(1, 5, 1).sum(-1) > 200, x,
     torch.tensor([[False], [True], [True]])),
]


class Operation(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, arg):
        return self.fn(arg)


print("Runtime", sys.version, torch.__version__)
capture = "TORCHLEAN_OP_TABLE" in os.environ
if capture:
    from torchlean.export import export_torchlean_graph_json

for name, fn, arg, expected in cases:
    module = Operation(fn).eval()
    graph = torch.export.export(module, (arg,))
    for call in (module, graph.module()):
        torch.testing.assert_close(call(arg), expected, rtol=0, atol=0)
    print("Exported", name, [str(n.target) for n in graph.graph.nodes if n.op == "call_function"])
    if capture:
        path = Path(name + ".json")
        try:
            export_torchlean_graph_json(module, arg, str(path), require_torch_export=True)
        except Exception as error:
            print("Rejected", name, type(error).__name__, str(error)[:800])
        else:
            print("Captured", name, path.stat().st_size)
