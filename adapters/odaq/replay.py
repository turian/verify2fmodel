"""Replay the pinned ODAQ stage. Only aggregate evidence leaves the worker."""
import argparse
from array import array
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import torch
from torch2fmodel import batch, waveform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from progress import progress
from receipt import candidate_receipt, write_receipt
from checks import LIMITS, Divergence, check, compare, controls, identity

PIN = "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d"
PILOT = {"DE_ElephantsDream_LD0": 0, "LP_11_guitar": 2,
         "PE_39_clapping": 4, "SH_13_glockenspiel": 6}
DEVELOPMENT_WHEEL = "19126c1f2ed3f1234b8dc9b3a1c62950b2cd8d7abffdfbf6da223501e9086c19"


def save_wav(path, signal):
    raw = array("h", signal.T.reshape(-1).tolist()).tobytes()
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", ""))
        f.writeframes(raw)
    with wave.open(str(path), "rb") as f:
        check(f.getnframes() == signal.shape[1] and f.readframes(f.getnframes()) == raw,
              "WAV round trip")


def reference(pair, pcm, source, shims, observe):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        ref, test = pcm(pair, "reference"), pcm(pair, "estimate")
        save_wav(root / "pair-ref.wav", ref)
        save_wav(root / "pair-test.wav", test)
        row, _ = observe("pair", root, source, shims, root)
        scores = row["features_and_score"]
        return dict(pair=identity(pair), bounds=row["bounds"], warmup=row["warmup"],
                    stored=row["stored"], reads=row["reads"], detected=row["pc_mask"],
                    padding=max(0, row["reads"][-1][0] + 2048 - ref.shape[1]),
                    avg_mod_diff_1b=scores["avg_mod_diff1"], adb_b=scores["adb"],
                    raw=scores["raw"], clipped=scores["clipped"])


def schedule(pair, ref, plan, detected):
    reads = list(plan.reads(ref))
    last = reads[-1]
    check(not last.samples[:, last.physical_samples:].any(), "nonzero EOF padding")
    return dict(pair=identity(pair), bounds=list(plan.bounds), warmup=plan.warmup_frames,
                stored=list(plan.retained), detected=detected.tolist(),
                reads=[[r.sample_start, r.sample_start, r.retained_relative] for r in reads],
                padding=2048 - last.physical_samples)


@torch.inference_mode()
def decisions(pairs, reader, pcm):
    result = {}
    for group in reader.batches(pairs):
        refs, tests = (torch.stack([pcm(p, k) for p in group]) for k in ("reference", "estimate"))
        multi = batch._batch_precursors(refs, tests)
        for i, (pair, ref, test) in enumerate(zip(group, refs, tests, strict=True)):
            single = waveform._precursors(ref, test)
            plan = single.plan
            check(plan == multi.plans[i], "batch read plan")
            mask = multi.retained_mask[i]
            check(mask.nonzero().flatten().tolist() == list(plan.retained), "batch retained")
            check(multi.eligible_mask[i].nonzero().flatten().tolist()
                  == [f for f in plan.retained if f >= 24], "batch warmup")
            check(torch.equal(single.probability > .5, multi.probability[i, mask] > .5),
                  "batch detections")
            result[pair["id"]] = schedule(pair, ref, plan, single.probability > .5)
    return result


def report(rows, expected, actual, name):
    total = 0
    peaks = {key: 0.0 for key in LIMITS}
    counts = defaultdict(int)
    for n, pair in enumerate(rows, 1):
        key = pair["id"]
        baseline = expected[identity(pair)]
        for mode in ("scalar", "batch"):
            try:
                errors = compare(baseline, actual[key]["decisions"] | actual[key][mode])
            except Divergence as exc:
                raise Divergence(f"{name} row {n} {mode} {exc}") from None
            for field, error in errors.items():
                peaks[field] = max(peaks[field], error)
        total += len(baseline["stored"])
        counts[key.split("_")[0]] += 1
    summary = dict(trials=len(rows), unique=len(expected), references=len({key[0] for key in expected}),
                   frames=total, by_condition=counts, max_abs=peaks)
    print(name, json.dumps(summary), flush=True)
    return summary


def run(product, candidate_dir=None, check_wheel_only=False):
    # Import the experiment adapters explicitly. Never add the source package to sys.path.
    experiments = product / "experiments"
    sys.path[:0] = [str(experiments / "odaq"), str(experiments / "frozen-challenge")]
    import score_stage as tool
    if candidate_dir is None:
        identity_record = None
        wheel_dir, expected_wheel = product / "dist", DEVELOPMENT_WHEEL
    else:
        identity_record = json.loads((candidate_dir / "identity.json").read_text())
        wheel_dir, expected_wheel = candidate_dir, identity_record["wheel_sha256"]
    wheel, = wheel_dir.glob("*.whl")
    observed_wheel = tool.wheel_hash(wheel)  # Checks every installed Python module against the wheel.
    check(observed_wheel == expected_wheel and tool.LIMITS == LIMITS, "candidate lock")
    print("Installed wheel verified", observed_wheel, flush=True)
    if check_wheel_only:
        return
    if candidate_dir is not None:
        check(os.environ.get("EXTEND") == "true", "candidate requires the full original replay")
    from evaluate import observe, prepare_observer
    from trace import ARCHIVES
    stage = Path.cwd() / "stage"
    reader = tool.load_reader(Path("reader.py"))
    pairs = reader.inventory(stage, PIN)
    unique = {identity(p): p for p in pairs}
    check(len(unique) == 194 and len({k[0] for k in unique}) == 22, "unexpected PCM inventory")
    pilot = [sorted((p for p in pairs if p["id"].startswith(trial + "/")),
                    key=lambda p: p["id"])[index] for trial, index in PILOT.items()]
    check(len({identity(p)[0] for p in pilot}) == 4, "pilot references")
    runtime = dict(python=sys.version.split()[0], torch=torch.__version__,
                   octave=subprocess.check_output(["octave", "--version"], text=True).splitlines()[0],
                   ffmpeg=json.loads((stage / "manifest.json").read_text())["ffmpeg"],
                   mcgill_archive_sha256=ARCHIVES["mcgill"][0],
                   observer_revision=subprocess.check_output(
                       ["git", "-C", str(product), "rev-parse", "HEAD"], text=True).strip())
    print("Inputs", PIN, observed_wheel, json.dumps(runtime), flush=True)

    def pcm(pair, role):
        return tool.pcm(reader, stage, pair, role)

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=4) as pool:
        source, shims = prepare_observer(Path(tmp))

        def original(pair):
            return reference(pair, pcm, source, shims, observe)

        pending = [pool.submit(original, p) for p in pilot]
        # Use the public installed paths for both CPU outputs. Capture masks separately.
        actual = {}
        maxima = dict.fromkeys(LIMITS, 0.0)
        for group in progress(reader.batches(pairs), "CPU trials"):
            gates = decisions(group, reader, pcm)
            rows = tool.compare(reader, stage, group, "cpu")
            for pair, row in zip(group, rows, strict=True):
                key = pair["id"]
                check(row["id"] == key and identity(row) == identity(pair), "row order")
                actual[key] = row | {"decisions": gates[key]}
                for field in LIMITS:
                    delta = abs(row["scalar"][field] - row["batch"][field])
                    maxima[field] = max(maxima[field], delta)
        check(len(actual) == len(pairs) == 210, "candidate coverage")
        print("CPU scalar/batch", len(actual), "pairs, 22 references, 194 distinct pairs,",
              json.dumps(maxima), flush=True)
        expected = {identity(p): task.result() for p, task in zip(pilot, pending, strict=True)}
        controls(*list(expected.values())[:2])
        report(pilot, expected, actual, "McGill pilot")
        if os.environ.get("EXTEND") == "true":
            remaining = [p for k, p in unique.items() if k not in expected]
            groups = (remaining[i:i + 4] for i in range(0, len(remaining), 4))
            for group in progress(groups, "McGill pairs", parallel=True, completed=len(expected)):
                for p, row in zip(group, pool.map(original, group), strict=True):
                    expected[identity(p)] = row
                report(group, {identity(p): expected[identity(p)] for p in group}, actual,
                       f"McGill through {len(expected)}")
            check(expected.keys() == unique.keys(), "original coverage")
            full = report(pairs, expected, actual, "McGill full")
            if identity_record is not None:
                receipt = candidate_receipt(identity_record, observed_wheel, PIN, runtime, full, maxima)
                write_receipt(receipt, os.environ["GITHUB_STEP_SUMMARY"], os.environ["GITHUB_OUTPUT"])


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("product", type=Path, help="pinned experiment helpers and reference driver")
        parser.add_argument("--candidate-dir", type=Path, help="authenticated qualified-dist handoff")
        parser.add_argument("--check-wheel-only", action="store_true")
        args = parser.parse_args()
        run(args.product.resolve(), args.candidate_dir, args.check_wheel_only)
    except Divergence as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        # Private inputs and per-row scores can appear in exception text.
        import traceback
        frames = [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(error.__traceback__)]
        raise SystemExit(f"{type(error).__name__} at {frames}") from None
