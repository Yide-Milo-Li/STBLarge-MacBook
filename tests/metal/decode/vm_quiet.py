"""Wait for stable system VM counters before starting a cold measurement."""
import math
import time


def wait_for_vm_quiet(sample, seconds):
    """Bound the wait independently of the worker's runtime and warm-up limits."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("expected a positive VM quiet interval")
    start = time.monotonic()
    deadline = start + max(600, 2 * seconds)
    keys = ("compressions", "pageouts", "swapins", "swapouts", "swap_used_mb")
    previous = stable = None
    count = 0
    while True:
        # A slow sample may return long after it read its counters. Only the
        # time up to its start is known to be quiet.
        began = time.monotonic()
        counters = sample(pressure=True)
        count += 1
        now = time.monotonic()
        if any(k not in counters for k in (*keys, "pressure_level")):
            raise ValueError("VM preflight needs memory and pressure counters")
        values = tuple(counters[k] for k in keys)
        if counters["pressure_level"] != 1:
            stable = None
        elif stable is None or values != previous:
            stable = now
        elif began - stable >= seconds:
            return dict(requested_seconds=seconds, stable_seconds=round(began - stable, 3),
                        waited_seconds=round(now - start, 3), samples=count, end=counters)
        if now >= deadline:
            raise ValueError(f"VM counters did not stay quiet for {seconds} s")
        previous = values
        time.sleep(min(5, seconds, deadline - now))
