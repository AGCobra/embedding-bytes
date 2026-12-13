#!/usr/bin/env python3
"""Compute raw embedding storage or whole vectors per storage budget.

Count dense values only. Account separately for index structures, metadata,
quantization scales, alignment and replicas. No third-party packages required.

    python3 vector_bytes.py --count 1000000 --dimensions 1536
    python3 vector_bytes.py --budget 1 --unit GiB --dimensions 1536 --dtype int8
    python3 -m doctest vector_bytes.py

>>> storage_bytes(1_000_000, 1536)
6144000000
>>> storage_bytes(2, 1536) == 3 * 4096
True
>>> [storage_bytes(1, 1536, t) for t in WIDTH]
[6144, 3072, 1536]
>>> [capacity(2**30, 1536, t) for t in WIDTH]
[(174762, 4096), (349525, 1024), (699050, 1024)]
>>> capacity(10**9, 1536)
(162760, 2560)
>>> capacity(4095, 1024)
(0, 4095)
>>> budget_bytes('0.1', 'GiB')
107374182
>>> storage_bytes(10**15, 10**6)
4000000000000000000000
>>> storage_bytes(2, 0)
Traceback (most recent call last):
    ...
ValueError: dimensions must be an integer >= 1
"""

import argparse
import json
import re

WIDTH = {"float32": 4, "float16": 2, "int8": 1}
UNITS = {"B": 1}
for _i, _name in enumerate(["kB", "MB", "GB", "TB", "PB"], 1):
    UNITS[_name] = 1000 ** _i
    UNITS[_name[0].upper() + "iB"] = 1024 ** _i


def _integer(name, value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def bytes_per_vector(dimensions, dtype="float32"):
    """Return the byte length of one tightly packed vector."""
    if dtype not in WIDTH:
        raise ValueError("dtype must be float32, float16 or int8")
    return _integer("dimensions", dimensions, 1) * WIDTH[dtype]


def storage_bytes(count, dimensions, dtype="float32"):
    """Return the exact payload size in bytes for count dense vectors."""
    return _integer("count", count) * bytes_per_vector(dimensions, dtype)


def capacity(budget, dimensions, dtype="float32"):
    """Return (whole vectors, remaining bytes) given a budget in bytes."""
    return divmod(_integer("budget", budget), bytes_per_vector(dimensions, dtype))


def budget_bytes(amount, unit="B"):
    """Convert decimal text to whole bytes, dropping any fractional byte."""
    if unit not in UNITS:
        raise ValueError("unsupported unit")
    if not isinstance(amount, str) or not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]{0,6})?|\.[0-9]{1,6})", amount):
        raise ValueError("budget must be nonnegative decimal text with up to six decimal places")
    whole, _, fraction = amount.partition(".")
    return int(whole + fraction) * UNITS[unit] // 10 ** len(fraction)


def main():
    parser = argparse.ArgumentParser(description="Raw storage for dense embeddings.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--count", type=int, help="Number of vectors")
    mode.add_argument("--budget", help="Storage capacity (defaults to bytes)")
    parser.add_argument("--unit", choices=UNITS, help="Unit of --budget")
    parser.add_argument("--dimensions", required=True, type=int)
    parser.add_argument("--dtype", choices=WIDTH, default="float32")
    args = parser.parse_args()
    if args.count is not None and args.unit:
        parser.error("--unit only applies to --budget")
    try:
        result = {"dtype": args.dtype, "dimensions": args.dimensions,
                  "bytes_per_vector": bytes_per_vector(args.dimensions, args.dtype)}
        if args.budget is not None:
            budget = budget_bytes(args.budget, args.unit or "B")
            count, left = capacity(budget, args.dimensions, args.dtype)
            result.update(budget_bytes=budget, remaining_bytes=left)
        else:
            count = args.count
        result.update(vectors=count, storage_bytes=storage_bytes(count, args.dimensions, args.dtype))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
