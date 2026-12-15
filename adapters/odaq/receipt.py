"""Serialize only aggregate observations from a complete qualified ODAQ replay."""
import hashlib
import json
import math
from pathlib import Path

from checks import LIMITS, check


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
    line = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256((line + "\n").encode()).hexdigest()
    print("ODAQ release receipt", digest, line, flush=True)
    with Path(summary).open("a") as report:
        print(f"Full ODAQ release replay. SHA-256 `{digest}`.\n\n```json\n{line}\n```", file=report)
    with Path(outputs).open("a") as out:
        print(f"receipt_sha256={digest}", file=out)
