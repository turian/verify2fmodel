"""Check that partial ODAQ studies and unrelated jobs cannot qualify a revision."""
import json
import unittest

from release import BLOCKED, FAIL, ODAQ_INPUTS, PASS, PENDING, REPO, STEPS, check, full_odaq


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.ref = "a" * 40
        self.run = dict(id=7, head_sha=self.ref, path=".github/workflows/boundaries.yml",
                        head_branch="main", event="push", repository={"full_name": REPO},
                        head_repository={"full_name": REPO}, run_attempt=2,
                        status="completed", conclusion="success")
        self.job = dict(id=9, name="boundaries", run_id=7, run_attempt=2, head_sha=self.ref,
                        status="completed", conclusion="success",
                        steps=[dict(name=s, conclusion="success") for s in STEPS["suite"]])

    def read(self, path):
        if path == "runs/7":
            return self.run
        if path == "runs/7/attempts/2/jobs?per_page=100":
            return dict(jobs=[self.job], total_count=1)
        self.fail(f"unexpected API path {path}")

    def test_exact_revision_and_mandatory_steps(self):
        self.assertEqual(check(self.ref, 7, "suite", self.read)[0], PASS)
        self.assertEqual(check("b" * 40, 7, "suite", self.read)[0], FAIL)
        self.job["steps"][0]["conclusion"] = "skipped"
        self.assertEqual(check(self.ref, 7, "suite", self.read)[0], BLOCKED)
        self.job["run_attempt"] = 1
        self.assertEqual(check(self.ref, 7, "suite", self.read)[0], FAIL)
        self.run.update(status="in_progress", conclusion=None)
        self.assertEqual(check(self.ref, 7, "suite", self.read)[0], PENDING)

    def test_full_requires_pilot_and_final_aggregate_from_the_pinned_inputs(self):
        lines = ["Inputs " + " ".join(ODAQ_INPUTS),
                 "CPU scalar/batch 210 pairs, 22 references, 194 distinct pairs, {}",
                 "McGill pilot " + json.dumps(dict(trials=4, unique=4))]
        def log():
            return "\n".join("2026-12-15T00:00:00Z " + line for line in lines)
        self.assertEqual(full_odaq(log())[0], BLOCKED)
        lines.append("McGill full " + json.dumps(dict(trials=210, unique=194)))
        self.assertEqual(full_odaq(log())[0], PASS)
        manifest, wheel, mcgill = ODAQ_INPUTS
        lines[0] = f"Inputs {manifest} {wheel} " + json.dumps({"mcgill_archive_sha256": mcgill})
        self.assertEqual(full_odaq(log())[0], PASS)
        self.run.update(path=".github/workflows/odaq.yml", event="workflow_dispatch")
        self.job.update(name="ODAQ original-driver comparison",
                        steps=[dict(name=s, conclusion="success") for s in STEPS["odaq-full"]])
        def read_study(path, *, raw=False):
            if raw:
                self.assertEqual(path, "jobs/9/logs")
                return log()
            return self.read(path)
        self.assertEqual(check(self.ref, 7, "odaq-full", read_study)[0], PASS)
        self.job["steps"][-1]["conclusion"] = "skipped"
        self.assertEqual(check(self.ref, 7, "odaq-full", read_study)[0], BLOCKED)
        cpu = lines.pop(1)
        self.assertEqual(full_odaq(log())[0], BLOCKED)
        lines.insert(1, cpu)
        lines[-1] = "McGill full " + json.dumps(dict(trials=210, unique=193))
        self.assertEqual(full_odaq(log())[0], FAIL)
        lines[0] = lines[0].replace(wheel, "b" * 64)
        self.assertEqual(full_odaq(log())[0], FAIL)
        lines[0] = f"Inputs {manifest} {wheel}   "
        self.assertEqual(full_odaq(log())[0], BLOCKED)


if __name__ == "__main__":
    unittest.main()
