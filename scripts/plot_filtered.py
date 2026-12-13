"""Plot filtered-search throughput per strategy at each selectivity, from filtered_bench output.

  ./build/filtered_bench data/sift/sift | tee results/sift1m/filtered.txt
  python scripts/plot_filtered.py results/sift1m/filtered.txt --ef 80 -o docs/filtered_sift1m.png

For graph strategies, uses the rows at the chosen ef; pre-filter has no ef. Recall is printed on each bar.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SECTION = re.compile(r"^selectivity (\S+)%")
ROW = re.compile(r"^\s+(pre-filter|post-filter|in-graph|adaptive)\s+(\S+)\s+([0-9.]+)\s+([0-9.]+)")

parser = argparse.ArgumentParser()
parser.add_argument("file")
parser.add_argument("--ef", type=int, default=80)
parser.add_argument("--post-ef", type=int, default=160, help="post-filter row to use (it only ran at 40 and 160)")
parser.add_argument("-o", "--out", default="docs/filtered_sift1m.png")
args = parser.parse_args()

data = {}  # selectivity label -> method -> (recall, qps)
current = None
for line in Path(args.file).read_text().splitlines():
    if m := SECTION.match(line):
        current = m.group(1).replace("p", ".") + "%"
        data[current] = {}
    elif (m := ROW.match(line)) and current:
        method, ef, recall, qps = m.group(1), m.group(2), float(m.group(3)), float(m.group(4))
        want = {"pre-filter": "-", "post-filter": str(args.post_ef)}.get(method, str(args.ef))
        if ef == want:
            data[current][method] = (recall, qps)

methods = ["pre-filter", "post-filter", "in-graph", "adaptive"]
labels = list(data)
width = 0.2
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, method in enumerate(methods):
    xs = [j + (i - 1.5) * width for j in range(len(labels))]
    qps = [data[s].get(method, (0, 0))[1] for s in labels]
    rec = [data[s].get(method, (0, 0))[0] for s in labels]
    bars = ax.bar(xs, qps, width, label=method)
    for bar, r in zip(bars, rec):
        ax.annotate(f"{r:.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center",
                    va="bottom", fontsize=6, rotation=90, xytext=(0, 2), textcoords="offset points")
ax.set_xticks(range(len(labels)), [f"{s} pass" for s in labels])
ax.set_yscale("log")
ax.set_ylabel("queries per second (log scale)")
ax.set_title(f"Filtered search on SIFT1M (graph ef={args.ef}; recall@10 on each bar)")
ax.grid(True, axis="y", which="both", alpha=0.3)
ax.set_ylim(top=ax.get_ylim()[1] * 3)  # room for the recall labels
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)
fig.tight_layout()
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out, dpi=150)
print(f"saved {args.out}")
