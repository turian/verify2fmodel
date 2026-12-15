"""Generated reference challenge. No recordings and no release verdict."""
from array import array
from hashlib import sha256
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch
import wave

import torch
import torch2fmodel as model
from torch2fmodel import functional

sys.path.insert(0, str(Path(sys.argv[1]) / "experiments/frozen-challenge"))
from evaluate import prepare_observer, run


def save(path, data):
    raw = array("h", data.T.flatten().tolist()).tobytes()
    with wave.open(str(path), "wb") as out:
        out.setparams((len(data), 2, 48000, 0, "NONE", ""))
        out.writeframes(raw)
    return sha256(raw).hexdigest()


def cases():
    i = torch.arange(65536)
    zero = torch.zeros((1, len(i)), dtype=torch.float64)
    tone = (10000 * ((i // 24) % 2 * 2 - 1)).double()[None]
    yield "silent", zero, zero
    yield "false-positive", zero, tone
    for level in (40, 41):
        yield f"constant-{level}", zero + level, zero + level
    for end in (256, 24571, 24572, 25595, 25596):
        x = zero.clone()
        x[0, [256, end]] = 201
        yield f"impulse-{end}", x, x
    islands = tone.clone()
    islands[:, 8192:56192] = 0
    yield "gap-control", islands, islands
    yield "gap-error", islands, tone
    stereo = torch.cat([tone, -tone])
    yield "antiphase", stereo, torch.zeros_like(stereo)
    yield "downmix", stereo.mean(dim=0, keepdim=True), tone
    for name, values in (("loss", [40.25]*5), ("gain", [40.75]+[39.75]*4),
                         ("ties", [40.5]*5), ("above", [math.nextafter(40.5, 41)]*5),
                         ("alternate", [41, -41, 41, -41, 41])):
        x = torch.tensor(values, dtype=torch.float64).repeat(1, 1024)
        yield name, x, tone[:, :x.size(1)]


def measure(name, ref, test, root, source, shims):
    pcm = ref.round().short()
    estimate = test.short()
    plan = model.mcgill_read_plan(pcm)
    sums = lambda x: x.double().abs().unfold(-1, 5, 1).sum(-1).max().item()
    print(name, "sum", sums(ref), sums(pcm), "bounds", plan.bounds, "frames", len(plan.retained))
    r, t = root / "ref.wav", root / "test.wav"
    print("input", save(r, pcm), save(t, estimate))
    bounds = run(source, shims, r, t, "bounds")
    lo, hi = bounds["driver_frame_limits"]
    assert list(plan.bounds) == bounds["bounds"] and plan.retained == range(lo, hi+1)
    with patch.object(functional, "score_batch", wraps=functional.score_batch) as spy:
        score = model.two_f_model(test / 32768, ref / 32768, channel_dim=0)
        assert torch.equal(spy.call_args.args[0][0], pcm)
    mod, adb = model.features(pcm, test)
    raw, clipped = model.score_from_features(mod, adb)
    print("wheel", mod.item(), adb.item(), raw.item(), clipped.item(), score.item())
    assert abs(score.item() - clipped.item()) <= 4e-8
    bits = run(source, shims, r, t, "original")["feature_bits"]
    a, m = (struct.unpack(">d", bytes.fromhex(v))[0] for v in bits)
    original = 56.1345 / (1 + (-0.0282*m - 0.8628)**2) - 27.1451*a + 86.3515
    print("McGill", m, a, original)
    assert abs(m-mod.item()) <= 1e-8 and abs(a-adb.item()) <= 1e-9
    assert abs(original-raw.item()) <= 4e-8


half = torch.tensor([math.nextafter(.5, 0), .5, math.nextafter(.5, 1)], dtype=torch.float64)
x = torch.cat([half, -half]).repeat(1, 1024)
with patch.object(functional, "score_batch", wraps=functional.score_batch) as spy:
    model.two_f_model(x / 32768, x / 32768, channel_dim=0)
    target, estimate = spy.call_args.args
    assert target[0, 0, :6].tolist() == [0, 0, 1, 0, 0, -1]
    assert torch.equal(estimate[0], x)
    print("half-count control passed")
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    source, shims = prepare_observer(root)
    panel = list(cases())
    failures = []
    start = monotonic()
    for n, (name, ref, test) in enumerate(panel, 1):
        try:
            measure(name, ref, test, root, source, shims)
        except Exception as exc:
            failures.append(name)
            print("ERROR", name, type(exc).__name__, str(exc)[-450:])
        elapsed = monotonic() - start
        print(f"Progress {n}/{len(panel)} elapsed {elapsed:.1f}s remaining ~{elapsed*(len(panel)-n)/n:.1f}s")
    assert not failures, failures
