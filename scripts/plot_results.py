"""Plot recall vs. queries-per-second from saved benchmark outputs.

Save each run's output to a text file, then plot them together:
  ./build/hnsw_bench ... > results/ours.txt
  python scripts/hnswlib_baseline.py ... > results/hnswlib.txt
  python scripts/plot_results.py results/ours.txt results/hnswlib.txt -o docs/recall_qps.png

Each file's legend label is its file name. Any line that starts with "ef recall QPS ..." numbers is used.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROW = re.compile(r"^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)")


def read_curve(path):
    ef, recall, qps = [], [], []
    for line in Path(path).read_text().splitlines():
        m = ROW.match(line)
        if m:
            ef.append(int(m.group(1)))
            recall.append(float(m.group(2)))
            qps.append(float(m.group(3)))
    return ef, recall, qps


parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+")
parser.add_argument("-o", "--out", default="docs/recall_qps.png")
parser.add_argument("--title", default="Recall vs. throughput (single thread)")
args = parser.parse_args()

fig, ax = plt.subplots(figsize=(7, 4.5))
for f in args.files:
    ef, recall, qps = read_curve(f)
    if not ef:
        print(f"warning: no result rows found in {f}")
        continue
    ax.plot(recall, qps, marker="o", label=Path(f).stem)
    for e, r, q in zip(ef, recall, qps):
        ax.annotate(f"ef={e}", (r, q), textcoords="offset points", xytext=(4, 4), fontsize=7)
ax.set_xlabel("recall@10")
ax.set_ylabel("queries per second (log scale)")
ax.set_yscale("log")
ax.set_title(args.title)
ax.grid(True, which="both", alpha=0.3)
ax.legend()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print(f"saved {args.out}")
