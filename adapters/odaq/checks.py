"""Compare discrete observations and unrounded values without disclosing scores."""
import math

LIMITS = {"avg_mod_diff_1b": 1e-8, "adb_b": 1e-9, "raw": 4e-8, "clipped": 4e-8}


class Divergence(ValueError):
    pass


def check(condition, where):
    if not condition:
        raise Divergence(where)


def identity(pair):
    return pair["reference_sha256"], pair["estimate_sha256"]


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
