"""Read a verifier revision's hosted proof checks or full development-wheel ODAQ study."""
import argparse
import json
import re
import subprocess
import sys

REPO = "turian/verify2fmodel"
STEPS = {
    "suite": (
        "Check the offline ODAQ comparison controls",
        "Check the source digests, Rust fixtures, Lean statements and threshold mutation",
        "Replay the model and reject a weaker theorem in a clean sandbox",
    ),
    "odaq-full": (
        "Fetch the original programs and stage the same full-length recordings as Zimtohrli",
        "Replay joint-stereo CPU scoring against the original McGill driver",
    ),
}
# Manifest, installed development wheel, historical McGill release, in Inputs-line order.
ODAQ_INPUTS = (
    "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d",
    "19126c1f2ed3f1234b8dc9b3a1c62950b2cd8d7abffdfbf6da223501e9086c19",
    "3ea1d0d6edc72ca5a13566369e011c35a485c81d72b0d4812e6025252a175b7a",
)
PASS, FAIL, BLOCKED, PENDING = range(4)


def github(path, *, raw=False):
    command = ["gh", "api"]
    if raw:
        command.append("--allow-escape-sequences")
    result = subprocess.run([*command, f"repos/{REPO}/actions/{path}"],
                            capture_output=True, text=True, check=True, timeout=60)
    return result.stdout if raw else json.loads(result.stdout)


def full_odaq(log):
    # Restrict parsing to aggregate stdout records emitted by the study.
    lines = [row.partition(" ")[2] for row in log.splitlines()]
    inputs = [row.split(" ", 3)[1:] for row in lines if row.startswith("Inputs ")]
    if len(inputs) != 1 or len(inputs[0]) != 3:
        return BLOCKED, "missing unique ODAQ input record"
    manifest, wheel, runtime = inputs[0]
    if not runtime.strip():
        return BLOCKED, "missing McGill input digest"
    # Older runs put the McGill hash first. The newer record names it in JSON.
    mcgill = (json.loads(runtime)["mcgill_archive_sha256"] if runtime.startswith("{")
              else runtime.split()[0])
    if (manifest, wheel, mcgill) != ODAQ_INPUTS:
        return FAIL, "ODAQ input digests differ or are missing"
    if sum(row.startswith("CPU scalar/batch 210 pairs, 22 references, 194 distinct pairs,")
           for row in lines) != 1:
        return BLOCKED, "missing 210-trial CPU aggregate"
    for label, trials, unique in (("McGill pilot", 4, 4), ("McGill full", 210, 194)):
        rows = [row[len(label) + 1:] for row in lines if row.startswith(label + " ")]
        if not rows:
            return BLOCKED, f"missing {label} aggregate"
        if len(rows) != 1:
            return FAIL, f"duplicate {label} aggregate"
        record = json.loads(rows[0])
        if (record["trials"], record["unique"]) != (trials, unique):
            return FAIL, f"wrong {label} coverage"
    return PASS, "development wheel, 210 trials, 22 references and 194 original-driver pairs"


def check(ref, run_id, scope, api=github):
    workflow, event, names = (("boundaries.yml", "push", ("boundaries",)) if scope == "suite"
                              else ("odaq.yml", "workflow_dispatch", ("compare", "ODAQ original-driver comparison")))
    if run_id is None:
        rows = api(f"workflows/{workflow}/runs?branch=main&event={event}&head_sha={ref}&per_page=1")
        if not rows["workflow_runs"]:
            return BLOCKED, f"no {workflow} run for {ref}"
        run_id = rows["workflow_runs"][0]["id"]
    run = api(f"runs/{run_id}")
    if (run["id"], run["head_sha"], run["path"], run["head_branch"], run["event"],
        run["repository"]["full_name"], run["head_repository"]["full_name"]) != (
            run_id, ref, ".github/workflows/" + workflow, "main", event, REPO, REPO):
        return FAIL, "run ID, repository, revision, branch, event or workflow differs"
    attempt = run["run_attempt"]
    url = f"https://github.com/{REPO}/actions/runs/{run_id}/attempts/{attempt}"
    if run["status"] != "completed":
        return PENDING, url
    if run["conclusion"] in ("failure", "timed_out"):
        return FAIL, f"{run['conclusion']} {url}"
    if run["conclusion"] != "success":
        return BLOCKED, f"{run['conclusion']} {url}"
    page = api(f"runs/{run_id}/attempts/{attempt}/jobs?per_page=100")
    if len(page["jobs"]) != page["total_count"]:
        return BLOCKED, f"incomplete job inventory {url}"
    jobs = [job for job in page["jobs"] if job["name"] in names]
    if len(jobs) != 1:
        return BLOCKED, f"expected exactly one {scope} job {url}"
    job = jobs[0]
    if (job["run_id"], job["run_attempt"], job["head_sha"]) != (run_id, attempt, ref):
        return FAIL, f"job identity differs {url}"
    if job["status"] != "completed" or job["conclusion"] != "success":
        return BLOCKED, f"missing successful {scope} job {url}"
    for name in STEPS[scope]:
        verdicts = [s["conclusion"] for s in job["steps"] if s["name"] == name]
        if verdicts != ["success"]:
            return BLOCKED, f"missing successful step '{name}' {url}"
    if scope == "odaq-full":
        code, detail = full_odaq(api(f"jobs/{job['id']}/logs", raw=True))
        return code, f"{detail} {url}"
    return PASS, f"verifier Rust/Lean and offline ODAQ checks only {url}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="full verifier commit SHA on main")
    parser.add_argument("--run", type=int, help="exact verifier Actions run ID")
    parser.add_argument("--scope", choices=STEPS, default="suite")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.ref) or (args.run is not None and args.run < 1):
        parser.error("provide a full lowercase commit SHA and positive run ID")
    try:
        code, message = check(args.ref, args.run, args.scope)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
        code, message = BLOCKED, f"cannot read required evidence ({type(error).__name__})"
    print(("PASS", "FAIL", "BLOCKED", "PENDING")[code], args.scope, args.ref, message)
    return code


if __name__ == "__main__":
    sys.exit(main())
