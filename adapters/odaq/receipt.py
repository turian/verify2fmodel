"""Keep partial timing evidence separate from a complete qualified ODAQ replay."""
import hashlib
import json
import math
from pathlib import Path

from checks import LIMITS, TIMED_PAIRS, check, identity as pcm_identity


def timing_receipt(observed_wheel, manifest, runtime, timed, seconds):
    ordered = [pcm_identity(pair) for pair in timed]
    check(len(ordered) == len(set(ordered)) == TIMED_PAIRS, "timing coverage")
    check(runtime["workers"] in (16, 24) and math.isfinite(seconds) and seconds > 0, "timing run")
    encoded = json.dumps(ordered, separators=(",", ":")).encode()
    return {
        "study": "ODAQ-v1-BSU-timing-only", "qualifies_release": False,
        "manifest_sha256": manifest, "wheel_sha256": observed_wheel, "runtime": runtime,
        "pilot_pairs_excluded": 4, "timed_pairs": len(ordered),
        "selection_sha256": hashlib.sha256(encoded).hexdigest(),
        "mcgill_seconds": seconds, "pairs_per_minute": len(ordered) * 60 / seconds,
    }


def candidate_receipt(identity, observed_wheel, manifest, runtime, aggregate, cpu_errors):
    check(identity["wheel_sha256"] == observed_wheel, "installed wheel digest")
    check((aggregate["trials"], aggregate["unique"], aggregate["references"]) == (210, 194, 22),
          "full original coverage")
    check(set(aggregate["max_abs"]) == set(cpu_errors) == set(LIMITS), "aggregate error fields")
    for errors in (aggregate["max_abs"], cpu_errors):
        for field, limit in LIMITS.items():
            check(math.isfinite(errors[field]) and 0 <= errors[field] <= limit, field)
    # Select public fields explicitly. Individual inputs, grades, scores and traces stay on the worker.
    return {
        "schema_version": 1, "profile": "mcgill-v1r0-basic", "study": "ODAQ-v1-BSU-full",
        "candidate": {k: identity[k] for k in ("source_sha", "verifier_sha", "run_id", "run_attempt",
                      "artifact_id", "artifact_digest", "wheel_sha256", "sdist_sha256", "mode")},
        "manifest_sha256": manifest, "runtime": runtime,
        "trials": aggregate["trials"], "distinct_pcm_pairs": aggregate["unique"],
        "references": aggregate["references"], "retained_frames": aggregate["frames"],
        "maximum_absolute_error_from_original": aggregate["max_abs"],
        "maximum_absolute_error_between_cpu_modes": cpu_errors,
    }


def write_receipt(receipt, summary, outputs):
    check(receipt["study"] == "ODAQ-v1-BSU-full", "full replay receipt required")
    line = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256((line + "\n").encode()).hexdigest()
    print("ODAQ release receipt", digest, line, flush=True)
    with Path(summary).open("a") as report:
        print(f"Full ODAQ release replay. SHA-256 `{digest}`.\n\n```json\n{line}\n```", file=report)
    with Path(outputs).open("a") as out:
        print(f"receipt_sha256={digest}", file=out)
