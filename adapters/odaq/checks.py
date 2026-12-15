"""Compare discrete observations and unrounded values without disclosing scores."""
from collections import Counter
import math

LIMITS = {"avg_mod_diff_1b": 1e-8, "adb_b": 1e-9, "raw": 4e-8, "clipped": 4e-8}
CONDITION_COUNTS = {"DE": 70, "LP": 28, "PE": 28, "SH": 28, "TM": 28, "UN": 28}
WORKERS = (4, 16, 24)
TIMED_PAIRS = 48


class Divergence(ValueError):
    def __init__(self, where, operands=None):
        super().__init__(where)
        self.operands = operands  # Worker memory only, never part of the public message.


def check(condition, where):
    if not condition:
        raise Divergence(where)


def identity(pair):
    return pair["reference_sha256"], pair["estimate_sha256"]


def validate_mode(workers, *, extend, timing_only, wheel_only, candidate):
    check(workers in WORKERS, "unsupported worker count")
    if timing_only:
        check(not extend and not wheel_only and workers in (16, 24),
              "timing requires 16 or 24 workers without EXTEND or wheel-only mode")
    elif candidate and not wheel_only:
        check(extend, "candidate requires the full original replay")


def replay_plan(pairs, pilot, timing_only):
    """Keep the full manifest order, including repeats, unless explicitly timing a sample."""
    unique = {identity(p): p for p in pairs}
    check(len(pairs) == 210 and len(unique) == 194 and len({k[0] for k in unique}) == 22,
          "unexpected PCM inventory")
    selected = {identity(p) for p in pilot}
    check(len(pilot) == len({k[0] for k in selected}) == 4 and selected <= unique.keys(),
          "pilot references")
    remaining = [p for key, p in unique.items() if key not in selected]
    if timing_only:
        remaining = [remaining[i * len(remaining) // TIMED_PAIRS] for i in range(TIMED_PAIRS)]
        pairs = pilot + remaining
    return pairs, remaining


def worker_groups(pairs, workers):
    check(workers in WORKERS, "unsupported worker count")
    return (pairs[i:i + workers] for i in range(0, len(pairs), workers))


def compare(expected, actual):
    for field in ("pair", "bounds", "warmup", "stored", "reads", "padding", "detected"):
        if expected[field] != actual[field]:
            raise Divergence(field, (expected[field], actual[field]))
    return _value_errors(expected, actual)


def _value_errors(expected, actual):
    errors = {}
    for name, tolerance in LIMITS.items():
        left, right = expected[name], actual[name]
        delta = abs(left - right)
        if not math.isfinite(delta) or delta > tolerance:
            raise Divergence(name, (left, right))
        if name == "raw" and (left <= 0, left >= 100) != (right <= 0, right >= 100):
            raise Divergence("clip branch", (left, right))
        errors[name] = delta
    return errors


class _TrialErrors:
    """Count each trial once, even when we compare two modes or reuse a PCM observation."""

    def __init__(self):
        self.counts = Counter()
        self.peaks = {}

    def add(self, key, *comparisons):
        condition, separator, _ = key.partition("_")
        check(separator and condition in CONDITION_COUNTS, "unexpected trial condition")
        self.counts[condition] += 1
        peaks = self.peaks.setdefault(condition, dict.fromkeys(LIMITS, 0.0))
        for errors in comparisons:
            for field, delta in errors.items():
                peaks[field] = max(peaks[field], delta)

    def summary(self, full):
        check(self.counts, "empty trial group")
        overall = {field: max(p[field] for p in self.peaks.values()) for field in LIMITS}
        result = dict(by_condition=dict(self.counts), max_abs=overall)
        # A pilot or intermediate group can have only one trial in a condition.
        if full:
            check(self.counts == CONDITION_COUNTS, "condition coverage")
            result["max_abs_by_condition"] = self.peaks
        return result


def cpu_summary(rows, actual, *, full):
    totals = _TrialErrors()
    for n, pair in enumerate(rows, 1):
        key = pair["id"]
        row = actual[key]
        try:
            totals.add(key, _value_errors(row["scalar"], row["batch"]))
        except Divergence as exc:
            raise Divergence(f"CPU row {n} scalar/batch {exc}", exc.operands) from None
    return totals.summary(full)


def original_summary(rows, expected, actual, name, *, cpu=None):
    totals = _TrialErrors()
    frames = 0
    for n, pair in enumerate(rows, 1):
        key = pair["id"]
        baseline = expected[identity(pair)]
        errors = []
        for mode in ("scalar", "batch"):
            try:
                errors.append(compare(baseline, actual[key]["decisions"] | actual[key][mode]))
            except Divergence as exc:
                raise Divergence(f"{name} row {n} {mode} {exc}", exc.operands) from None
        totals.add(key, *errors)
        frames += len(baseline["stored"])
    summary = totals.summary(full=cpu is not None)
    if cpu is not None:
        summary["cpu_max_abs_by_condition"] = cpu["max_abs_by_condition"]
    return dict(trials=len(rows), unique=len(expected), references=len({k[0] for k in expected}),
                frames=frames, **summary)


def controls(first, second):
    for change, field in [({"pair": second["pair"]}, "pair"),
                          ({"stored": first["stored"][:-1]}, "stored")]:
        try:
            compare(first, first | change)
        except Divergence as exc:
            check(str(exc) == field, "wrong negative control")
        else:
            raise Divergence("undetected " + field + " control")
