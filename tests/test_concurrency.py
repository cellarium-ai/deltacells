# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from deltacells._concurrency import ordered_map


def test_ordered_map_yields_in_order():
    def slow_for_small(x):
        time.sleep(0.002 * (10 - x % 10))  # earlier items finish later
        return x * x

    with ThreadPoolExecutor(4) as pool:
        assert list(ordered_map(pool, slow_for_small, range(50), window=8)) == [x * x for x in range(50)]


@pytest.mark.parametrize("window", [1, 3, 100])
def test_ordered_map_window_bounds_tasks_in_flight(window):
    submitted = []
    lock = threading.Lock()

    def record(x):
        with lock:
            submitted.append(x)
        return x

    with ThreadPoolExecutor(2) as pool:
        for i, x in enumerate(ordered_map(pool, record, range(20), window=window)):
            assert x == i
            time.sleep(0.001)
            with lock:
                assert len(submitted) <= i + window + 1


def test_ordered_map_cancels_waiting_tasks_when_the_caller_stops():
    started, release = threading.Event(), threading.Event()
    ran = []

    def fn(x):
        ran.append(x)
        if x == 1:
            started.set()
            release.wait(5)
        return x

    with ThreadPoolExecutor(1) as pool:
        results = ordered_map(pool, fn, range(100), window=10)
        assert next(results) == 0
        assert started.wait(5)  # item 1 is running; items 2 to 10 are waiting in the pool
        results.close()  # the caller stops early: the waiting items are cancelled
        release.set()
    assert ran == [0, 1]


def test_ordered_map_cancels_waiting_tasks_on_error():
    ran = []

    def fn(x):
        ran.append(x)
        if x == 0:
            raise RuntimeError("boom")
        time.sleep(0.01)
        return x

    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError, match="boom"):
            list(ordered_map(pool, fn, range(100), window=10))
    assert len(ran) < 10
