"""Separate eager execution, plain graph export, and strict capture on real package functions."""
import os
import sys
from pathlib import Path
from importlib.metadata import distribution
import torch


class Call(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


def test(label, fn, *args):
    module = Call(fn).eval()
    expected = module(*args)
    print(label, "eager", expected)
    try:
        graph = torch.export.export(module, args)
    except Exception as err:
        print(label, "export failed", type(err).__name__, str(err)[:750])
        return
    torch.testing.assert_close(graph.module()(*args), expected, rtol=0, atol=0)
    print(label, "export exact", sorted({str(n.target) for n in graph.graph.nodes
                                         if n.op == "call_function"}))
    if "TORCHLEAN_OP_TABLE" not in os.environ:
        return
    from torchlean.export import export_torchlean_graph_json
    path = Path(label + ".json")
    try:
        export_torchlean_graph_json(module, args, str(path), require_torch_export=True)
    except Exception as err:
        print(label, "capture failed", type(err).__name__, str(err)[:750])
    else:
        print(label, "captured", path.stat().st_size)


torch.set_num_threads(1)
package = sys.argv[1]
dist = distribution(package)
print(package, dist.version, dist.locate_file(""), torch.__version__)
if package == "torch2fmodel":
    import torch2fmodel as model
    test("features", model.score_from_features, torch.tensor([0., 20.], dtype=torch.float64),
         torch.tensor([0., 1.], dtype=torch.float64))
    test("frames", model.mcgill_frames, torch.tensor([[-40, 40, -40, 40, -40]], dtype=torch.int16))
else:
    from torchzimtohrli.functional import zimtohrli
    from torchzimtohrli._nsim import nsim, reduce_channels, _sqrt
    t = torch.arange(192, dtype=torch.float32)
    target = (0.5 * torch.sin(2 * torch.pi * 440 * t / 48000)).repeat(2, 1)
    preds = torch.stack((target[0], 0.6 * target[1].roll(23)))
    test("waveforms", zimtohrli, preds, target)
    values = torch.tensor([[0., 0.], [0.25, 0.5]])
    test("mean", lambda v: reduce_channels(v, "mean"), values)
    test("rms", lambda v: reduce_channels(v, "rms"), values)
    test("masked_sqrt", _sqrt, values)
    a = torch.tensor([[[1., 2.], [2., 3.]]])
    test("nsim", nsim, a, a.flip(-1), torch.tensor([[[0, 0], [1, 1]]]), torch.tensor([2]))
