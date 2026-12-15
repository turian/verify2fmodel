"""Exercise cold and warm comparison with generated stereo PCM only."""
from array import array
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay
import torch
from checks import CONDITION_COUNTS, Divergence, check, identity
from test_observation import Synthetic


class Reader(Synthetic):
    @staticmethod
    def batches(pairs):
        for start in range(0, len(pairs), 4):
            yield pairs[start:start + 4]


def inventory(stage):
    def store(signal):
        data = array("f", (signal.float() / 32768).flatten().tolist()).tobytes()
        digest = sha256(data).hexdigest()
        (stage / f"{digest}.f32le").write_bytes(data)
        return digest

    i = torch.arange(26 * 1024)
    ref = torch.stack([6000 * ((i // k) % 2 * 2 - 1) for k in (37, 53)])
    references = [store(ref + n) for n in range(22)]
    pairs = []
    for label, count in CONDITION_COUNTS.items():
        for _ in range(count):
            n = len(pairs) % 194
            pairs.append(dict(id=f"{label}_generated/{len(pairs)}", samples_per_channel=len(i),
                              reference_sha256=references[n % 22], estimate_sha256=store(ref // 3 + n)))
    return pairs


def main(product):
    # Enter through the full caller in a fresh interpreter before any observer imports.
    with TemporaryDirectory() as empty, TestCase().assertRaisesRegex(
            ValueError, "missing or linked ODAQ stage or manifest"):
        replay.run(product, stage=Path(empty))
    import score_stage as tool
    wheel, = (product / "dist").glob("*.whl")
    digest = tool.wheel_hash(wheel)
    check(digest == replay.DEVELOPMENT_WHEEL, "development wheel")
    with TemporaryDirectory() as folder:
        stage = Path(folder)
        pairs = inventory(stage)
        pilot = [pairs[i] for i in (0, 70, 98, 126)]
        path = stage / "mcgill-answers.json"
        runtime = dict(workers=4)
        # No private stage, recording, release identity or receipt in this experiment.
        def compare(saved=None):
            start = monotonic()
            with patch.object(replay, "reference", wraps=replay.reference) as original:
                result = replay.compare_inventory(tool, Reader, stage, pairs, pilot, runtime, digest,
                                                  extend=True, provenance={"fixture": "generated"},
                                                  reuse_answers=saved)
            seen = [identity(call.args[0]) for call in original.call_args_list]
            expected = {identity(p) for p in (pilot if saved else pairs)}
            check(len(seen) == len(expected) and set(seen) == expected, "original call coverage")
            print("Synthetic comparison", len(seen), "originals in", monotonic() - start, "seconds")
            return result

        cold = compare()
        saved = sha256(path.read_bytes()).hexdigest()
        warm = compare(saved)
        TestCase().assertEqual(cold, warm)
        check(warm["trials"] == 210 and warm["unique"] == 194, "warm coverage")
        real = replay.observe_group

        def corrupt(*args):
            rows = real(*args)
            for row in rows:
                if row["id"] == pairs[100]["id"]:
                    for mode in ("scalar", "batch"):
                        row[mode]["raw"] += 1
            return rows

        with patch.object(replay, "observe_group", corrupt), TestCase().assertRaisesRegex(
                Divergence, "McGill private replay row 101 scalar raw"):
            compare(saved)
        check(sha256(path.read_bytes()).hexdigest() == saved, "answers changed")
        print("PASS generated cold/warm equality and shared row 101 error rejection")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
