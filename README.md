# Embedding storage calculator and SQLite measurements

A 1,536-dimensional float32 vector takes **6,144 bytes**. One million take **6.144 GB** (5.72 GiB) as a packed array. One GiB holds **174,762** complete vectors with 4,096 bytes left.

| Format | Bytes per vector | GB per million | Vectors per GiB |
|---|---:|---:|---:|
| float32 | 6,144 | 6.144 | 174,762 |
| float16 | 3,072 | 3.072 | 349,525 |
| int8 | 1,536 | 1.536 | 699,050 |

Multiply rows by dimensions by bytes per value. Budget separately for metadata, quantization scales, indexes and replicas.

## How much does SQLite add?

We wrote 1,000 float32 vectors as BLOBs. Changing the SQLite page size from 4,096 to 8,192 bytes eliminated all 1,000 overflow pages but left the file at **8,208,384 bytes** each time. That’s 33.6% above the payload in this example.

See [page counts and the storage comparison](https://agcobra.github.io/embedding-bytes/) or [download all 21 results](storage.csv).

## Run locally

Use the [browser calculator](https://embedding-bytes.vercel.app/) or run Python 3 with the standard library.

```sh
python3 vector_bytes.py --count 1000000 --dimensions 1536
python3 vector_bytes.py --budget 1 --unit GiB --dimensions 1536 --dtype int8
python3 -m doctest vector_bytes.py
python3 measure.py
python3 measure.py --noise
```

The last two commands build temporary databases in the current folder, then remove them. The first run uses zeroes, the second uses seeded random values. SQLite builds without the dbstat table leave the overflow column blank. File sizes can vary by SQLite version and settings.
