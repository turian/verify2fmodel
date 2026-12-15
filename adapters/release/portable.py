"""Submit observed fields from the installed wheel to the portable comparator."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1] / "verification"
STAGES = ("calibration", "boundary")


def compare(python, wheel, name):
    pack = json.loads((KIT / "fixtures.json").read_bytes())
    # Supply only the requested recipes, with no authority or expected fields.
    inputs = [
        dict(id=case["id"], profile=group["profile"], stage=group["stage"],
             recipe=pack["inputs"][case["id"]])
        for group in pack["stages"] if group["stage"] in STAGES
        for case in group["cases"]
    ]
    results = Path(f"{name}.jsonl")
    data = subprocess.check_output([python, "-IB", HERE / "observe_gate.py", wheel, "--portable"],
                                   input=json.dumps(inputs).encode())
    results.write_bytes(data)
    run = subprocess.run([sys.executable, "-IB", KIT / "check.py", "--comparator", "./compare",
                          "--results", results], text=True, stdout=subprocess.PIPE)
    print(f"Portable replay {name}\n{run.stdout}", end="", flush=True)
    lines = run.stdout.splitlines()
    wrong = name == "inclusive"
    expected = []
    for group in pack["stages"]:
        for case in group["cases"]:
            label = f'{group["stage"]}/{case["id"]}'
            if wrong and label == "boundary/sum-200":
                expected.append(f"FAIL {label}.end: expected 0, observed 4")
            elif group["stage"] in STAGES:
                expected.append(f"PASS {label}")
            else:
                expected.append(f"NOT MEASURED {label}")
    if (run.returncode != int(wrong) or sorted(lines) != sorted(expected)
            or sum(line.startswith("PASS ") for line in lines) != 7 - int(wrong)):
        raise ValueError(f"Unexpected {name} portable verdicts or coverage")
    for row in data.decode("utf-8").splitlines():
        print(f"Portable JSONL {name} {row}")
    return sha256(data).hexdigest()
