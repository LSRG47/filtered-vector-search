"""Reference numbers from hnswlib (the standard C++ HNSW library) on the same data and settings.

Usage: python scripts/hnswlib_baseline.py data/siftsmall/siftsmall [k] [M] [ef_construction] [build_threads]
(the prefix is the path without _base.fvecs / _query.fvecs / _groundtruth.ivecs)
"""
import sys
import time

import hnswlib
import numpy as np


def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    dim = raw[0]
    rows = raw.reshape(-1, dim + 1)[:, 1:]
    return rows.view(dtype) if dtype == np.float32 else rows


prefix = sys.argv[1]
k = int(sys.argv[2]) if len(sys.argv) > 2 else 10
M = int(sys.argv[3]) if len(sys.argv) > 3 else 16
efc = int(sys.argv[4]) if len(sys.argv) > 4 else 200
build_threads = int(sys.argv[5]) if len(sys.argv) > 5 else 1

base = read_vecs(f"{prefix}_base.fvecs", np.float32)
queries = read_vecs(f"{prefix}_query.fvecs", np.float32)
truth = read_vecs(f"{prefix}_groundtruth.ivecs", np.int32)
print(f"base {base.shape[0]} x {base.shape[1]}, queries {len(queries)}, k = {k}, M = {M}, ef_construction = {efc}")

index = hnswlib.Index(space="l2", dim=base.shape[1])
index.init_index(max_elements=len(base), M=M, ef_construction=efc, random_seed=42)
index.set_num_threads(build_threads)
t = time.perf_counter()
index.add_items(base, np.arange(len(base)))
print(f"build: {time.perf_counter() - t:.2f} s ({build_threads} thread{'' if build_threads == 1 else 's'})\n")
index.set_num_threads(1)  # queries single-threaded, like our bench

print(f"{'ef':>6}  {'recall':>8}  {'QPS':>10}")
for ef in [10, 20, 40, 80, 160, 320]:
    if ef < k:
        continue
    index.set_ef(ef)
    t = time.perf_counter()
    # All queries in one call: hnswlib loops over them in C++, so Python's per-call overhead isn't counted.
    labels, _ = index.knn_query(queries, k=k)
    qps = len(queries) / (time.perf_counter() - t)
    hits = sum(len(set(found) & set(truth[i, :k])) for i, found in enumerate(labels))
    print(f"{ef:>6}  {hits / (len(queries) * k):>8.4f}  {qps:>10.1f}")
