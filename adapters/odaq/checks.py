"""Compare discrete observations and unrounded values without disclosing scores."""
import math

LIMITS = {"avg_mod_diff_1b": 1e-8, "adb_b": 1e-9, "raw": 4e-8, "clipped": 4e-8}
WORKERS = (4, 16, 24)
TIMED_PAIRS = 48


class Divergence(ValueError):
    pass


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
        check(expected[field] == actual[field], field)
    errors = {}
    for name, tolerance in LIMITS.items():
        left, right = expected[name], actual[name]
        delta = abs(left - right)
        check(math.isfinite(delta) and delta <= tolerance, name)
        if name == "raw":
            check((left <= 0, left >= 100) == (right <= 0, right >= 100), "clip branch")
        errors[name] = delta
    return errors


def controls(first, second):
    for change, field in [({"pair": second["pair"]}, "pair"),
                          ({"stored": first["stored"][:-1]}, "stored")]:
        try:
            compare(first, first | change)
        except Divergence as exc:
            check(str(exc) == field, "wrong negative control")
        else:
            raise Divergence("undetected " + field + " control")
