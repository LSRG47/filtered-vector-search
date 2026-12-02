"""Build a filtered-search benchmark on top of a SIFT-style dataset.

Every base vector gets an integer attribute `label` in [0, 1000), drawn uniformly at random
(so the filter is uncorrelated with where the vector sits in space). Each query gets a range
filter `lo <= label < hi` whose width sets the selectivity: the fraction of vectors that pass.
For each selectivity we compute the exact top-100 neighbors among the vectors that pass.

Usage:
  python scripts/make_filtered_workload.py data/siftsmall/siftsmall [max_queries]

Writes, next to the dataset (all in .ivecs format, so the C++ loader reads them directly):
  <prefix>_labels.ivecs                one row per base vector: [label]
  <prefix>_filter_s<pct>.ivecs         one row per query: [lo, hi]
  <prefix>_filtered_gt_s<pct>.ivecs    one row per query: top-100 passing ids (-1 = fewer than 100 pass)
"""
import sys
import time

import numpy as np

NUM_LABELS = 1000
SELECTIVITIES = [0.5, 0.1, 0.01, 0.001]
TOP = 100


def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    dim = raw[0]
    rows = raw.reshape(-1, dim + 1)[:, 1:]
    return rows.view(dtype) if dtype == np.float32 else rows


def write_ivecs(path, rows):
    rows = np.asarray(rows, dtype=np.int32)
    out = np.empty((rows.shape[0], rows.shape[1] + 1), dtype=np.int32)
    out[:, 0] = rows.shape[1]
    out[:, 1:] = rows
    out.tofile(path)


prefix = sys.argv[1]
max_queries = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

base = read_vecs(f"{prefix}_base.fvecs", np.float32)
queries = read_vecs(f"{prefix}_query.fvecs", np.float32)[:max_queries]
print(f"base {base.shape}, queries {queries.shape}")

rng = np.random.default_rng(42)
labels = rng.integers(0, NUM_LABELS, size=len(base))
write_ivecs(f"{prefix}_labels.ivecs", labels[:, None])
base_norms = (base.astype(np.float64) ** 2).sum(axis=1)

for s in SELECTIVITIES:
    t = time.perf_counter()
    width = max(1, round(s * NUM_LABELS))
    lo = rng.integers(0, NUM_LABELS - width + 1, size=len(queries))
    hi = lo + width
    gt = np.full((len(queries), TOP), -1, dtype=np.int32)
    passing_counts = []
    for i, q in enumerate(queries):
        ids = np.flatnonzero((labels >= lo[i]) & (labels < hi[i]))
        passing_counts.append(len(ids))
        if len(ids) == 0:
            continue
        # squared L2 = |x|^2 - 2 x.q + |q|^2  (|q|^2 is the same for every x, so it can be dropped)
        d = base_norms[ids] - 2.0 * (base[ids].astype(np.float64) @ q.astype(np.float64))
        n = min(TOP, len(ids))
        best = np.argpartition(d, n - 1)[:n] if len(ids) > n else np.arange(len(ids))
        best = best[np.argsort(d[best], kind="stable")]
        gt[i, :n] = ids[best]
    pct = f"{s * 100:g}".replace(".", "p")
    write_ivecs(f"{prefix}_filter_s{pct}.ivecs", np.stack([lo, hi], axis=1))
    write_ivecs(f"{prefix}_filtered_gt_s{pct}.ivecs", gt)
    print(f"selectivity {s:>6.1%}: ~{np.mean(passing_counts):,.0f} vectors pass per query, "
          f"ground truth in {time.perf_counter() - t:.1f} s")
