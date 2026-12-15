"""Check that partial ODAQ studies and unrelated jobs cannot qualify a revision."""
import hashlib
import json
from pathlib import Path
import unittest

from release import BLOCKED, FAIL, ODAQ_INPUTS, PASS, PENDING, REPO, STEPS, check, full_odaq


class CandidateRecord(unittest.TestCase):
    def test_records_describe_the_same_candidate(self):
        folder = Path(__file__).resolve().parents[1] / "results/torch2fmodel/0.9.0"
        names = ["checksums.sha256", "cuda.json", "evidence.json", "independent.json",
                 "matrix.json", "odaq.json", "qualification.json"]
        expected = "".join(f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}\n"
                           for n in names)
        self.assertEqual((folder / "record.sha256").read_text(), expected)
        manifest = json.loads((folder / "qualification.json").read_bytes())
        cpu_bytes = (folder / "evidence.json").read_bytes()
        self.assertEqual(hashlib.sha256(cpu_bytes).hexdigest(), manifest["evidence_sha256"])
        self.assertEqual(manifest["evidence_sha256"],
                         "afe34760369fa79780e31b0d25786f7836aca6909d3a218b8347ada77ca12224")
        self.assertEqual(hashlib.sha256((folder / "independent.json").read_bytes()).hexdigest(),
                         "f9e8b89899e0503c03eb85b7158be9d882d55bf4c27e277e3b6a7a2c1ba46f89")
        cpu = json.loads(cpu_bytes)
        self.assertEqual(cpu["commit"], manifest["source_sha"])
        self.assertEqual(cpu["reference_cpu"]["status"], "passed")
        wheel = "torch2fmodel-0.9.0-py3-none-any.whl"
        sdist = "torch2fmodel-0.9.0.tar.gz"
        hashes = {n: manifest["artifacts"][n]["sha256"] for n in (sdist, wheel)}
        self.assertEqual(cpu["artifacts"], hashes)
        self.assertEqual((folder / "checksums.sha256").read_text(),
                         "".join(f"{value}  {name}\n" for name, value in hashes.items()))
        matrix = json.loads((folder / "matrix.json").read_bytes())
        self.assertEqual(matrix["wheel_sha256"], hashes[wheel])
        for field in ("run_id", "run_attempt", "source_sha"):
            self.assertEqual(matrix[field], manifest[field])
        tests = matrix["passing_tests_in_each_job"]
        self.assertEqual(len(tests), 26)
        self.assertEqual(len(set(tests)), 26)
        rows = matrix["installations"]
        self.assertCountEqual([(r["python"], r["torch"]) for r in rows],
                              [(v, "2.13.0+cpu") for v in ("3.11.14", "3.12.12", "3.13.9",
                                                           "3.14.0", "3.15.0")]
                              + [("3.13.18", "2.15.0+cpu")])
        self.assertEqual(len({r["job"] for r in rows}), 6)
        for row in rows:
            self.assertEqual((row["tests"], row["examples"], row["modules"]), (len(tests), 37, 15))
            self.assertIs(row["checkout_rejected_and_restored"], True)
        replay = json.loads((folder / "independent.json").read_bytes())
        odaq = (folder / "odaq.json").read_bytes()
        self.assertEqual(hashlib.sha256(odaq).hexdigest(),
                         "5663bf174ebcff21782e5b32408b3cef890a138bde0e1b7477364c72ef4cee36")
        study = json.loads(odaq)
        self.assertEqual(study["retained_frames"], 121191)
        identity = dict(replay["candidate"])
        self.assertIs(identity.pop("include_odaq"), True)
        self.assertEqual(study["candidate"], identity)
        self.assertEqual(identity["mode"], "public")
        self.assertEqual(identity["wheel_sha256"], hashes[wheel])
        self.assertEqual(identity["sdist_sha256"], hashes[sdist])
        self.assertEqual(identity["source_sha"], manifest["source_sha"])
        self.assertEqual(identity["verifier_sha"], manifest["verifier"]["revision"])
        for field in ("run_id", "run_attempt"):
            self.assertEqual(identity[field], str(manifest[field]))
        self.assertEqual((replay["reads"], replay["retained"]), (64, 63))
        self.assertEqual(study["study"], "ODAQ-v1-BSU-full")
        self.assertEqual(study["runtime"]["mcgill_archive_sha256"], ODAQ_INPUTS[2])
        self.assertEqual(study["manifest_sha256"], ODAQ_INPUTS[0])
        self.assertEqual((study["trials"], study["references"], study["distinct_pcm_pairs"]),
                         (210, 22, 194))
        gpu = json.loads((folder / "cuda.json").read_bytes())
        self.assertEqual(gpu["runtime"]["sha256"], hashes[wheel])
        # The A100 job ran on this wheel before the CPU compatibility matrix changed.
        self.assertEqual(gpu["runtime"]["commit"], "7d41aacdf1c23d6891f7e429d2929910298824c2")
        self.assertEqual(gpu["runtime"]["sha256"],
                         "391fed8fa1bcb22439f8a30185ad85dbd3b9905523fa1c79abef211e6c847da3")
        self.assertEqual(gpu["qualification"]["verdict"], "FAIL")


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

    def test_extraction_requires_merged_revision_attempt_and_restoration(self):
        self.run.update(path=".github/workflows/extraction.yml")
        self.job.update(name="Check the extracted PCM16 gate and its mutation in Lean",
                        steps=[dict(name=s, conclusion="success") for s in STEPS["extraction"]])
        self.assertEqual(check(self.ref, 7, "extraction", self.read)[0], PASS)
        self.run.update(event="workflow_dispatch")
        self.assertEqual(check(self.ref, 7, "extraction", self.read, expected_attempt=2)[0], PASS)
        self.assertEqual(check(self.ref, 7, "extraction", self.read, expected_attempt=1)[0], FAIL)
        self.assertEqual(check("b" * 40, 7, "extraction", self.read)[0], FAIL)
        self.job["steps"][-1]["conclusion"] = "skipped"
        self.assertEqual(check(self.ref, 7, "extraction", self.read)[0], BLOCKED)
        self.run.update(event="pull_request")
        self.assertEqual(check(self.ref, 7, "extraction", self.read)[0], FAIL)

    def test_full_requires_pilot_and_final_aggregate_from_the_pinned_inputs(self):
        # Aggregate fields from run 49491634987, attempt 1. The legacy driver
        # recorded reference coverage on the CPU line alone.
        study = ("5ccaf2414549b6d84f10cae45512e2d865388735", 49491634987, 1, 152359485312)
        lines = ["Inputs " + " ".join(ODAQ_INPUTS) + " 3.12.12 2.13.0+cpu",
                 "CPU scalar/batch 210 pairs, 22 references, 194 distinct pairs, {}",
                 "McGill pilot " + json.dumps(dict(trials=4, unique=4, frames=1814)),
                 "McGill through 194 {}"]
        def log():
            return "\n".join("2026-12-15T00:00:00Z " + line for line in lines)
        self.assertEqual(full_odaq(log(), study=study)[0], BLOCKED)
        lines.append("McGill full " + json.dumps(dict(trials=210, unique=194, frames=121191)))
        self.assertEqual(full_odaq(log(), study=study)[0], PASS)
        self.assertEqual(full_odaq(log(), study=(self.ref, *study[1:]))[0], BLOCKED)
        self.assertEqual(full_odaq(log()[:-1], study=study)[0], BLOCKED)
        self.assertEqual(full_odaq(log().replace("22 references", "21 references"), study=study)[0], FAIL)
        manifest, wheel, mcgill = ODAQ_INPUTS
        lines[0] = f"Inputs {manifest} {wheel} " + json.dumps({"mcgill_archive_sha256": mcgill})
        lines[2] = "McGill pilot " + json.dumps(dict(trials=4, unique=4, references=4))
        self.assertEqual(full_odaq(log())[0], BLOCKED)
        lines[-1] = "McGill full " + json.dumps(dict(trials=210, unique=194, references=22))
        self.assertEqual(full_odaq(log())[0], PASS)
        for index in (1, 2, -1):
            with self.subTest(duplicate=lines[index].split()[0:2]):
                lines.append(lines[index])
                self.assertEqual(full_odaq(log())[0], FAIL)
                lines.pop()
                self.assertEqual(full_odaq(log())[0], PASS)
        self.assertEqual(full_odaq(log().replace('"references": 4', '"references": 3'))[0], FAIL)
        self.assertEqual(full_odaq(log().replace('"references": 22', '"references": 21'))[0], FAIL)
        self.assertEqual(full_odaq(log().replace('"unique": 194', '"unique": 193'))[0], FAIL)
        self.assertEqual(full_odaq(log().replace('"trials": 210', '"trials": 209'))[0], FAIL)
        self.assertEqual(full_odaq(log().replace(wheel, "b" * 64))[0], FAIL)
        self.run.update(path=".github/workflows/odaq.yml", event="workflow_dispatch")
        self.job.update(name="ODAQ original-driver comparison",
                        steps=[dict(name=s, conclusion="success") for s in STEPS["odaq-full"]])
        def read_study(path, *, raw=False):
            if raw:
                self.assertEqual(path, "jobs/9/logs")
                return log()
            return self.read(path)
        self.assertEqual(check(self.ref, 7, "odaq-full", read_study)[0], PASS)
        self.assertEqual(check("b" * 40, 7, "odaq-full", read_study)[0], FAIL)
        self.job["steps"][-1]["conclusion"] = "skipped"
        self.assertEqual(check(self.ref, 7, "odaq-full", read_study)[0], BLOCKED)
        cpu = lines.pop(1)
        self.assertEqual(full_odaq(log())[0], BLOCKED)
        lines.insert(1, cpu)
        lines[0] = f"Inputs {manifest} {wheel}   "
        self.assertEqual(full_odaq(log())[0], BLOCKED)


if __name__ == "__main__":
    unittest.main()
