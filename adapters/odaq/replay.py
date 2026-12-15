"""Replay the pinned ODAQ stage. Only aggregate evidence leaves the worker."""
import argparse
from hashlib import sha256
from inspect import getsource
from array import array
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic
from unittest.mock import patch
import wave

# Apply before importing Torch. The observer forwards the environment to each Octave process.
THREAD_LIMITS = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
os.environ.update(THREAD_LIMITS)

import torch
from torch2fmodel import batch, waveform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_stage import PIN, verify_stage
import answers
from progress import progress
from receipt import candidate_receipt, timing_receipt, write_receipt
from checks import (LIMITS, WORKERS, Divergence, check, controls, cpu_summary, identity,
                    original_summary, replay_plan, validate_mode, worker_groups)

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


def observe_group(tool, reader, stage, group):
    """Observe one public batch followed by its scalar calls. Only the main thread scores."""
    check(len(group) > 0, "empty observer group")
    batched, scalar = batch._batch_precursors, waveform._precursors
    captured = None
    gates = []

    def observe_batch(reference, test, **options):
        nonlocal captured
        check(captured is None and len(reference) == len(test) == len(group), "batch call count")
        rows = batched(reference, test, **options)
        check(len(rows.plans) == len(group), "batch plan count")
        shape = (len(group), max(plan.retained.stop for plan in rows.plans))
        check(rows.retained_mask.dtype == rows.eligible_mask.dtype == torch.bool
              and rows.retained_mask.shape == rows.eligible_mask.shape == rows.probability.shape == shape,
              "batch mask layout")
        captured = reference, test, rows
        return rows

    def observe_scalar(reference, test, **options):
        i = len(gates)
        check(captured is not None and i < len(group), "scalar call order")
        refs, tests, multi = captured
        pair = group[i]
        # The pinned comparison iterates views of the batch in order, even for repeated PCM.
        for role, signal, lane in (("reference", reference, refs[i]), ("estimate", test, tests[i])):
            check(signal.is_set_to(lane), "scalar lane order")
            check(signal.dtype == torch.int16 and signal.device.type == "cpu"
                  and torch.equal(signal, tool.pcm(reader, stage, pair, role)), "staged " + role)
        single = scalar(reference, test, **options)
        plan = single.plan
        check(plan == multi.plans[i], "batch read plan")
        mask = multi.retained_mask[i]
        check(mask.nonzero().flatten().tolist() == list(plan.retained), "batch retained")
        check(multi.eligible_mask[i].nonzero().flatten().tolist()
              == [f for f in plan.retained if f >= 24], "batch warmup")
        detected = single.probability > .5
        check(torch.equal(detected, multi.probability[i, mask] > .5), "batch detections")
        gates.append(schedule(pair, reference, plan, detected))
        return single

    # Return each original object unchanged and always restore both functions, including on error.
    with patch.object(batch, "_batch_precursors", observe_batch), \
            patch.object(waveform, "_precursors", observe_scalar):
        rows = tool.compare(reader, stage, group, "cpu")
    check(captured is not None and len(gates) == len(group) == len(rows), "precursor coverage")
    return [row | {"decisions": gate} for row, gate in zip(rows, gates, strict=True)]


def report(rows, expected, actual, name, *, cpu=None):
    summary = original_summary(rows, expected, actual, name, cpu=cpu)
    print(name, json.dumps(summary), flush=True)
    return summary


def run(product, candidate_dir=None, check_wheel_only=False, *, workers=4, timing_only=False,
        stage=Path("stage"), save_answers=False, reuse_answers=None):
    extend = os.environ.get("EXTEND") == "true"
    private = save_answers or reuse_answers is not None
    if private:
        check(extend and not timing_only and not check_wheel_only and not os.getenv("GITHUB_ACTIONS"),
              "private answers require an offline full comparison")
    validate_mode(workers, extend=extend, timing_only=timing_only, wheel_only=check_wheel_only,
                  candidate=candidate_dir is not None)
    if private:
        path = stage / "mcgill-answers.json"
        answers.preflight(product, path, save=save_answers)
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
        from test_observation import check_observation
        check_observation(tool, observe_group, schedule)
        return
    from evaluate import ARCHIVES
    verify_stage(stage)
    reader = tool.load_reader(Path("reader.py"))
    pairs = reader.inventory(stage, PIN)
    pilot = [sorted((p for p in pairs if p["id"].startswith(trial + "/")),
                    key=lambda p: p["id"])[index] for trial, index in PILOT.items()]
    runtime = dict(python=sys.version.split()[0], torch=torch.__version__,
                   workers=workers, thread_limits=THREAD_LIMITS,
                   octave=subprocess.check_output(["octave", "--version"], text=True).splitlines()[0],
                   ffmpeg=json.loads((stage / "manifest.json").read_text())["ffmpeg"],
                   mcgill_archive_sha256=ARCHIVES["mcgill"][0],
                   observer_revision=subprocess.check_output(
                       ["git", "-C", str(product), "rev-parse", "HEAD"], text=True).strip())
    print("Inputs", PIN, observed_wheel, json.dumps(runtime), flush=True)

    provenance = None
    if private:
        adapter = (getsource(save_wav) + getsource(reference)).encode()
        provenance = dict(runtime, manifest=PIN, adapter_sha256=sha256(adapter).hexdigest(),
                          reader_sha256=sha256(Path("reader.py").read_bytes()).hexdigest())
    compare_inventory(tool, reader, stage, pairs, pilot, runtime, observed_wheel, extend=extend,
                      timing_only=timing_only, identity_record=identity_record,
                      provenance=provenance, reuse_answers=reuse_answers)


def compare_inventory(tool, reader, stage, pairs, pilot, runtime, observed_wheel, *, extend,
                      timing_only=False, identity_record=None, provenance=None, reuse_answers=None):
    from evaluate import observe, prepare_observer

    workers = runtime["workers"]
    pairs, remaining = replay_plan(pairs, pilot, timing_only)
    identities = {identity(p) for p in pairs}
    path = stage / "mcgill-answers.json"
    if reuse_answers is not None:
        restored = answers.load(path, reuse_answers, provenance, identities)

    def pcm(pair, role):
        return tool.pcm(reader, stage, pair, role)

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=workers) as pool:
        source, shims = prepare_observer(Path(tmp))

        def original(pair):
            return reference(pair, pcm, source, shims, observe)

        pending = [pool.submit(original, p) for p in pilot]
        # The pilot threads run Octave. Only this thread invokes the installed Torch scorer.
        actual = {}
        for group in progress(reader.batches(pairs), "CPU trials"):
            rows = observe_group(tool, reader, stage, group)
            for pair, row in zip(group, rows, strict=True):
                key = pair["id"]
                check(row["id"] == key and identity(row) == identity(pair), "row order")
                actual[key] = row
        check(len(actual) == len(pairs) and actual.keys() == {p["id"] for p in pairs},
              "candidate coverage")
        cpu = cpu_summary(pairs, actual, full=not timing_only)
        maxima = cpu["max_abs"]
        print("CPU scalar/batch", len(actual), "pairs,", len({k[0] for k in identities}),
              "references,", len(identities), "distinct pairs,",
              json.dumps(maxima), flush=True)
        if not timing_only:
            print("CPU by condition", json.dumps(cpu), flush=True)
        expected = {identity(p): task.result() for p, task in zip(pilot, pending, strict=True)}
        controls(*list(expected.values())[:2])
        report(pilot, expected, actual, "McGill pilot")
        if not (extend or timing_only):
            return
        if reuse_answers is not None:
            answers.check_pilot(restored, expected)
            aggregate = report(pairs, restored, actual, "McGill private replay", cpu=cpu)
            print("Private replay only. Fresh 4, reused 190.", reuse_answers)
            return aggregate
        start = monotonic()
        groups = worker_groups(remaining, workers)
        for group in progress(groups, "McGill pairs", parallel=True, completed=len(expected)):
            for p, row in zip(group, pool.map(original, group), strict=True):
                expected[identity(p)] = row
            report(group, {identity(p): expected[identity(p)] for p in group}, actual,
                   f"McGill through {len(expected)}")
        elapsed = monotonic() - start
        check(expected.keys() == identities, "original coverage")
        aggregate = report(pairs, expected, actual, "McGill timing sample" if timing_only else "McGill full",
                           cpu=None if timing_only else cpu)
    if timing_only:
        timing = timing_receipt(observed_wheel, PIN, runtime, remaining, elapsed)
        print("ODAQ TIMING ONLY", json.dumps(timing, sort_keys=True, allow_nan=False), flush=True)
        return
    if provenance is not None:
        print("Private replay only. Fresh 194.", answers.save(path, provenance, expected))
        return aggregate
    if identity_record is not None:
        receipt = candidate_receipt(identity_record, observed_wheel, PIN, runtime, aggregate, maxima)
        write_receipt(receipt, os.environ["GITHUB_STEP_SUMMARY"], os.environ["GITHUB_OUTPUT"])


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("product", type=Path, help="pinned experiment helpers and reference driver")
        parser.add_argument("--candidate-dir", type=Path, help="authenticated qualified-dist handoff")
        inputs = parser.add_mutually_exclusive_group()
        inputs.add_argument("--check-wheel-only", action="store_true")
        inputs.add_argument("--stage", type=Path, default=Path("stage"),
                            help="read a private prepared ODAQ directory in place (default ./stage)")
        parser.add_argument("--workers", type=int, choices=WORKERS, default=4,
                            help="maximum parallel original-driver comparisons (default 4)")
        parser.add_argument("--timing-only", action="store_true",
                            help="after the pilot, time 48 pairs on 16 or 24 workers without qualifying")
        private = parser.add_mutually_exclusive_group()
        private.add_argument("--save-answers", action="store_true",
                             help="keep McGill answers in an authorized private stage")
        private.add_argument("--reuse-answers", metavar="SHA256",
                             help="check private McGill answers against an independent digest")
        args = parser.parse_args()
        run(args.product.resolve(), args.candidate_dir, args.check_wheel_only,
            workers=args.workers, timing_only=args.timing_only, stage=args.stage,
            save_answers=args.save_answers, reuse_answers=args.reuse_answers)
    except Divergence as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        # Private inputs and per-row scores can appear in exception text.
        import traceback
        frames = [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(error.__traceback__)]
        raise SystemExit(f"{type(error).__name__} at {frames}") from None
