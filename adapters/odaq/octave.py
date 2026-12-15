"""Offline synthetic throughput on the Octave profile. No release verdict."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checks import check, worker_groups

OBSERVER = "491f4d35d0210c5cdd0daead2003980547bd8a46"
THREADS = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def stage_observer(saved, root):
    # Import only the reviewed bytes, even if the input directory contains other code.
    for line in (HERE / "observer.sha256").read_text().splitlines():
        sha, name = line.split()
        data = (saved / name).read_bytes()
        check(hashlib.sha256(data).hexdigest() == sha, "observer digest")
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def cpu_limits():
    # The cgroup v2 root can omit cpu.max. Check the job and its parents.
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::/"):
            group = root / line[4:]
            if ".." not in group.parts:
                return [p.read_text().strip() for folder in (group, *group.parents)
                        if folder.is_relative_to(root) and (p := folder / "cpu.max").is_file()]
    return []


def benchmark(root, smoke):
    stage_observer(Path(os.environ["DEVBOX_DATA_DIR"]), root)
    sys.path.insert(0, str(root / "experiments/frozen-challenge"))
    from evaluate import ARCHIVES, observe, prepare_observer
    from inputs import MANIFEST, verify_inputs

    wavs = root / "wavs"
    verify_inputs(wavs)
    source, shims = prepare_observer(root)

    def original(case):
        with tempfile.TemporaryDirectory(dir=root) as work:
            row, _ = observe(case, wavs, source, shims, Path(work))
            return row

    # Use serial answers as controls. Time both pristine and instrumented Octave.
    baseline = {case: original(case) for case in ("A" if smoke else "ABCDE")}
    cases = "AA" if smoke else ("ABCDE" * 10)[:48]
    runs = []
    for workers in ((4,) if smoke else (16, 24)):
        start = monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for group in worker_groups(cases, workers):
                for case, result in zip(group, pool.map(original, group), strict=True):
                    check(result == baseline[case], "concurrent McGill disagreement")
        runs.append(dict(workers=workers, jobs=len(cases), seconds=monotonic() - start))
    return dict(study="synthetic-octave", qualifies_release=False, smoke=smoke,
                observer=OBSERVER, mcgill_sha256=ARCHIVES["mcgill"][0], wav_manifest=MANIFEST,
                octave=subprocess.check_output(["octave", "--version"], text=True).splitlines()[0],
                memory_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
                affinity=len(os.sched_getaffinity(0)), cpu_max=cpu_limits() or None,
                cpu=next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), threads=THREADS, runs=runs)


if __name__ == "__main__":
    os.environ.update(THREADS)
    with tempfile.TemporaryDirectory() as tmp:
        receipt = benchmark(Path(tmp), sys.argv[1:] == ["--smoke"])
    line = json.dumps(receipt, sort_keys=True, allow_nan=False)
    (Path(os.environ["DEVBOX_OUT_DIR"]) / "octave.json").write_text(line + "\n")
    print(line)
