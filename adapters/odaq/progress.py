"""Aggregate phase estimates for the ODAQ replay. No signal or score output."""
from datetime import datetime, timezone
from math import ceil
from time import monotonic, time


def duration(seconds):
    hours, rest = divmod(ceil(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def progress(groups, phase, *, parallel=False, completed=0, clock=monotonic, utc=time):
    """Report a group only when its caller finishes processing it successfully."""
    groups = list(groups)
    initial = completed
    total = completed + sum(map(len, groups))
    # Scalar scoring visits each sample. Each parallel wave waits for its longest pair.
    cost = max if parallel else sum
    weights = [cost(p["samples_per_channel"] for p in group) for group in groups]
    work = sum(weights)
    done = 0
    start = clock()
    print(f"{phase} {completed}/{total} | estimating after the first group", flush=True)
    for group, weight in zip(groups, weights, strict=True):
        yield group
        completed += len(group)
        done += weight
        elapsed = clock() - start
        message = f"{phase} {completed}/{total} | elapsed {duration(elapsed)}"
        if done == work:
            message += " | phase finished"
        elif elapsed > 0 and done > 0:
            remaining = elapsed * (work - done) / done
            finish = datetime.fromtimestamp(ceil(utc() + remaining), timezone.utc)
            message += f" | remaining ~{duration(remaining)} | ETA {finish:%Y-%m-%d %H:%M:%S} UTC"
        else:
            message += " | estimating"
        if elapsed > 0:
            message += f" | {(completed - initial) * 60 / elapsed:.2f} pairs/min"
        print(message, flush=True)
