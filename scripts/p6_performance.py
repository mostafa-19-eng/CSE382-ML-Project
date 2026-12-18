"""Read-only timings for local HotelIQ. Run with python -m scripts.p6_performance."""
from dataclasses import replace
from json import dumps
from statistics import median
from time import perf_counter

from demo.components.booking import example
from demo.inference import BookingInput, analyze_booking
from demo.services import artifacts


def timed(action):
    start = perf_counter()
    result = action()
    assert all(row["status"] == "ok" for row in result["tasks"].values()), result["errors"]
    return round((perf_counter() - start) * 1000, 2)


def series(action, count=7):
    samples = [timed(action) for _ in range(count)]
    return dict(samples=samples, minimum=min(samples), median=median(samples), maximum=max(samples))


def main():
    booking = BookingInput(**example())
    more = {"regression": ["voting", "xgb", "rf", "hist"], "classification": ["dt", "mlp"]}
    artifacts._load.cache_clear()
    artifacts.digest.cache_clear()
    first = timed(lambda: analyze_booking(booking))
    first_cache = artifacts._load.cache_info()._asdict()
    repeated = series(lambda: analyze_booking(replace(booking, LeadTime=booking.LeadTime + 1)))
    cached = artifacts._load.cache_info()._asdict()
    first_all = timed(lambda: analyze_booking(booking, comparison_options=more))
    all_cache = artifacts._load.cache_info()._asdict()
    warm_all = series(lambda: analyze_booking(booking, comparison_options=more))
    warm_cache = artifacts._load.cache_info()._asdict()
    assert first_cache["misses"] == cached["misses"] == 3
    assert all_cache["misses"] == warm_cache["misses"] == 5
    print(dumps(dict(first_prediction_ms=first, repeated_prediction_ms=repeated,
                     first_all_comparisons_ms=first_all, warm_comparison_ms=warm_all,
                     cache=dict(first=first_cache, repeat=cached, first_all=all_cache, warm_all=warm_cache)),
                indent=2))


if __name__ == "__main__":
    main()
