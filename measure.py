#!/usr/bin/env python3
"""Measure SQLite file size for fixed-length embedding BLOBs. Writes CSV to stdout."""
import argparse
import csv
import random
import sqlite3
import struct
import sys
import tempfile
from pathlib import Path

PAGE_SIZES = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
WIDTHS = {"float32": 4, "float16": 2, "int8": 1}


def samples(count, dimensions, dtype, noise):
    if not noise:
        sample = bytes(dimensions * WIDTHS[dtype])
        for _ in range(count):
            yield (sample,)
        return
    rng = random.Random(12345)
    fmt = struct.Struct("<" + str(dimensions) + {"float32": "f", "float16": "e", "int8": "b"}[dtype])
    for _ in range(count):
        if dtype == "int8":
            yield (fmt.pack(*(rng.randrange(-128, 128) for i in range(dimensions))),)
        else:
            yield (fmt.pack(*(rng.uniform(-1, 1) for i in range(dimensions))),)


def measure(path, page, dimensions, dtype, data):
    assert page in PAGE_SIZES and not path.exists()
    raw = dimensions * WIDTHS[dtype] * len(data)
    db = sqlite3.connect(path)
    try:
        db.execute(f"PRAGMA page_size = {page}")
        db.execute("PRAGMA auto_vacuum = NONE")
        db.execute("PRAGMA journal_mode = DELETE")
        db.execute("CREATE TABLE vectors(embedding BLOB NOT NULL)")
        with db:
            db.executemany("INSERT INTO vectors VALUES (?)", data)
        assert db.execute("PRAGMA page_size").fetchone()[0] == page
        assert db.execute("PRAGMA freelist_count").fetchone()[0] == 0
        assert db.execute("SELECT count(*), sum(length(embedding)) FROM vectors").fetchone() == (len(data), raw)
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        try:
            overflow = db.execute("SELECT count(*) FROM dbstat WHERE pagetype = 'overflow'").fetchone()[0]
        except sqlite3.OperationalError as error:
            if "no such table: dbstat" not in str(error):
                raise
            overflow = ""
    finally:
        db.close()
    size = path.stat().st_size
    assert size == page * pages
    return (sqlite3.sqlite_version, len(data), dimensions, dtype, page, pages, overflow, raw, size,
            size - raw, f"{100 * (size - raw) / raw:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--dimensions", type=int, default=1536)
    parser.add_argument("--noise", action="store_true", help="pack random values instead of zeroes")
    args = parser.parse_args()
    if min(args.rows, args.dimensions) < 1:
        parser.error("rows and dimensions must be positive")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("sqlite", "rows", "dimensions", "dtype", "page_bytes", "pages", "overflow_pages",
                  "raw_bytes", "file_bytes", "extra_bytes", "extra_percent"))
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        for dtype in WIDTHS:
            data = list(samples(args.rows, args.dimensions, dtype, args.noise))
            for page in PAGE_SIZES:
                path = Path(tmp) / "test.db"
                out.writerow(measure(path, page, args.dimensions, dtype, data))
                path.unlink()


if __name__ == "__main__":
    main()
