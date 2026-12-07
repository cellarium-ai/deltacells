# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""Helpers for running work on thread and process pools."""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, Future
from typing import Any


def ordered_map(pool: Executor, fn: Callable[[Any], Any], items: Iterable[Any], window: int) -> Iterator[Any]:
    """``map`` over a thread or process pool that yields the results in order, keeping at most ``window`` tasks in flight
    (and so at most that many results waiting).

    If the caller stops early (an error, or not consuming every result), the tasks that have not started are cancelled.
    """
    it = iter(items)
    pending: deque[Future] = deque(pool.submit(fn, x) for x in itertools.islice(it, window))
    try:
        while pending:
            result = pending.popleft().result()
            for x in itertools.islice(it, 1):
                pending.append(pool.submit(fn, x))
            yield result
    finally:
        for fut in pending:
            fut.cancel()
