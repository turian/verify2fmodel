"""Installed-wheel preflight with synthetic PCM only, before staging any recordings."""
from array import array
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import TestCase
from unittest.mock import patch

import torch
from torch2fmodel import batch, waveform

from checks import Divergence, check, compare, cpu_summary


class Synthetic:
    @staticmethod
    def batches(pairs):
        yield pairs

    @staticmethod
    def checked(path, digest, size):
        data = path.read_bytes()
        check(len(data) == size and hashlib.sha256(data).hexdigest() == digest, "fixture PCM")
        return data


def fixtures(stage):
    def store(signal):
        data = array("f", (signal.double() / 32768).flatten().tolist()).tobytes()
        digest = hashlib.sha256(data).hexdigest()
        (stage / f"{digest}.f32le").write_bytes(data)
        return digest

    i = torch.arange(28 * 1024 + 37)
    ref = torch.stack([6000 * ((i // k) % 2 * 2 - 1) for k in (37, 53)])
    delayed = ref.clone()
    delayed[:, :1504] = 0
    delayed[:, -2048:] = 0
    return [dict(id=key, samples_per_channel=len(i), reference_sha256=store(x),
                 estimate_sha256=store(y))
            for key, (x, y) in zip(("DE_0", "LP_1", "DE_2"),
                                   ((ref, ref), (ref, ref // 3), (delayed, -ref)), strict=True)]


def regroup(tool, stage, group, observe_group):
    with TestCase().assertRaisesRegex(Divergence, "^empty observer group$"):
        observe_group(tool, Synthetic, stage, [])
    baseline = observe_group(tool, Synthetic, stage, group)
    actual = {}
    for part in ([group[1], group[2]], [group[0]]):
        for pair, row in zip(part, observe_group(tool, Synthetic, stage, part), strict=True):
            check(row["id"] == pair["id"], "regrouped row order")
            actual[row["id"]] = row
    for pair, first in zip(group, baseline, strict=True):
        row = actual[pair["id"]]
        compare(first["decisions"] | first["scalar"], row["decisions"] | row["scalar"])
    summary = cpu_summary(group, actual, full=False)
    check(summary["by_condition"] == {"DE": 2, "LP": 1}, "regrouped conditions")
    changed = actual[group[1]["id"]]
    changed["batch"] = changed["batch"] | {"raw": changed["scalar"]["raw"] + 1}
    with TestCase().assertRaisesRegex(Divergence, "^CPU row 2 scalar/batch raw$") as error:
        cpu_summary(group, actual, full=False)
    check(error.exception.operands == (changed["scalar"]["raw"], changed["batch"]["raw"]),
          "private scalar/batch operands")


def two_pass(tool, stage, group, schedule):
    """The original decision pass followed by the unchanged public comparison."""
    refs, tests = (torch.stack([tool.pcm(Synthetic, stage, p, role) for p in group])
                   for role in ("reference", "estimate"))
    multi = batch._batch_precursors(refs, tests)
    gates = []
    for i, (pair, ref, test) in enumerate(zip(group, refs, tests, strict=True)):
        single = waveform._precursors(ref, test)
        plan = single.plan
        mask = multi.retained_mask[i]
        check(plan == multi.plans[i], "batch read plan")
        check(mask.nonzero().flatten().tolist() == list(plan.retained), "batch retained")
        check(multi.eligible_mask[i].nonzero().flatten().tolist()
              == [f for f in plan.retained if f >= 24], "batch warmup")
        check(torch.equal(single.probability > .5, multi.probability[i, mask] > .5),
              "batch detections")
        gates.append(schedule(pair, ref, plan, single.probability > .5))
    rows = tool.compare(Synthetic, stage, group, "cpu")
    return [row | {"decisions": gate} for row, gate in zip(rows, gates, strict=True)]


def measure(run, passes):
    calls = []

    def count(name, original):
        def counted(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)
        return counted

    with patch.object(batch, "_batch_precursors", count("batch", batch._batch_precursors)), \
            patch.object(waveform, "_precursors", count("scalar", waveform._precursors)):
        start = perf_counter()
        rows = run()
        elapsed = perf_counter() - start
    check(calls == (["batch"] + ["scalar"] * 3) * passes, "synthetic precursor count or order")
    return json.dumps(rows, allow_nan=False, sort_keys=True), elapsed


def faults(tool, stage, group, observe_group):
    batched, scalar = batch._batch_precursors, waveform._precursors
    refs, tests = (torch.stack([tool.pcm(Synthetic, stage, p, role) for p in group])
                   for role in ("reference", "estimate"))

    def interrupted(*_):
        # Exercise real public calls with one change to the pinned caller's sequence.
        references = refs.flip(0) if fault == "staged reference" else refs
        estimates = tests.flip(0) if fault == "staged estimate" else tests
        if fault == "early scalar":
            tool.twof.features(references[0], estimates[0])
        tool.twof.features_batch(references, estimates)
        if fault == "batch call count":
            tool.twof.features_batch(references, estimates)
        order = list(range(len(group)))
        if fault == "missing scalar":
            order.pop()
        if fault == "extra scalar":
            order.append(0)
        if fault == "scalar lane order":
            order[0], order[1] = order[1], order[0]
        for i in order:
            tool.twof.features(references[i], estimates[i])
        # A full row count must not conceal an omitted precursor call.
        return group

    def corrupt(*args, **kwargs):
        rows = batched(*args, **kwargs)
        if fault == "batch plan count":
            return rows._replace(plans=rows.plans[:-1])
        if fault == "batch read plan":
            # The delayed reference gives the first lane a different plan at the same width.
            return rows._replace(plans=rows.plans[::-1])
        if fault == "mask width":
            return rows._replace(retained_mask=rows.retained_mask[:, :-1])
        if fault == "mask dtype":
            return rows._replace(eligible_mask=rows.eligible_mask.to(torch.uint8))
        if fault == "batch retained":
            return rows._replace(retained_mask=~rows.retained_mask)
        if fault == "batch warmup":
            return rows._replace(eligible_mask=~rows.eligible_mask)
        if fault == "batch detections":
            return rows._replace(probability=(rows.probability <= .5).double())
        return rows

    cases = {
        "early scalar": "scalar call order",
        "missing scalar": "precursor coverage",
        "extra scalar": "scalar call order",
        "batch call count": "batch call count",
        "scalar lane order": "scalar lane order",
        "staged reference": "staged reference",
        "staged estimate": "staged estimate",
        "batch plan count": "batch plan count",
        "batch read plan": "batch read plan",
        "mask width": "batch mask layout",
        "mask dtype": "batch mask layout",
        "batch retained": "batch retained",
        "batch warmup": "batch warmup",
        "batch detections": "batch detections",
    }
    for fault, reason in cases.items():
        with patch.object(tool, "compare", interrupted), patch.object(batch, "_batch_precursors", corrupt):
            with TestCase().assertRaisesRegex(Divergence, f"^{reason}$", msg=fault):
                observe_group(tool, Synthetic, stage, group)
            check(batch._batch_precursors is corrupt and waveform._precursors is scalar,
                  "observer restoration")
    return len(cases)


@torch.inference_mode()
def check_observation(tool, observe_group, schedule):
    with TemporaryDirectory() as directory:
        stage = Path(directory)
        group = fixtures(stage)
        runs = {2: lambda: two_pass(tool, stage, group, schedule),
                1: lambda: observe_group(tool, Synthetic, stage, group)}
        expected, _ = measure(runs[2], 2)
        gates = [row["decisions"] for row in json.loads(expected)]
        check(gates[0]["padding"] > 0 and gates[-1]["warmup"] > 0
              and gates[-1]["stored"][-1] >= 24, "synthetic coverage")
        check(measure(runs[1], 1)[0] == expected, "synthetic warmup equivalence")
        times = {1: [], 2: []}
        for passes in (2, 1, 1, 2) * 2:
            result, seconds = measure(runs[passes], passes)
            check(result == expected, "synthetic replay equivalence")
            times[passes].append(seconds)
        regroup(tool, stage, group, observe_group)
        controls = faults(tool, stage, group, observe_group)
        check(measure(runs[1], 1)[0] == expected, "restored replay")
        print(f"Synthetic stereo exact replay and {controls} controls passed.",
              f"CPU threads {torch.get_num_threads()}, four-run medians.",
              f"Two passes (2 batch, 6 scalar) {median(times[2]):.3f}s.",
              f"One pass (1 batch, 3 scalar) {median(times[1]):.3f}s.", flush=True)
