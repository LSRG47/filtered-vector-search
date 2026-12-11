# Filtered Vector Search

A vector search engine written from scratch in C++, built for **filtered** nearest-neighbor queries
("the 10 most similar items *where category = shoes and price < 50*"), benchmarked against hnswlib.

**Status:** In progress. HNSW works (multi-layer, from scratch); benchmarking against hnswlib on SIFT1M is next.

## Why filtered search
Plain approximate nearest-neighbor search is well covered by HNSW. Adding filters breaks the usual approaches:
- **Pre-filtering** (filter first, then search the survivors exactly) is slow when many items pass the filter.
- **Post-filtering** (search, then drop results that fail the filter) loses recall when few items pass.

This project measures both baselines across filter selectivities, then designs an approach that does better.

## Roadmap
| Milestone | Status |
|---|---|
| 1. Data loader, exact (brute-force) search, recall/QPS benchmark, tests, CI | Done |
| 2a. HNSW Stage A: single-layer graph, beam search, diverse neighbor selection | Done |
| 2b. HNSW Stage B: random levels, greedy descent through upper layers, reusable visited tags | Done |
| 3. Benchmark vs hnswlib on SIFT | Next |
| 4. Performance: SIMD distances, memory layout, multithreading | Planned |
| 5. Filtered search: pre/post-filter baselines, then a filter-aware method | Planned |
| 6. Product quantization, on-disk index, server | Stretch |

## Results
_HNSW numbers coming with milestone 2. Reference curve from hnswlib on SIFT-small:_

![Recall vs QPS](docs/recall_qps.png)

## Problems I hit
- **Linking each new node to its M closest neighbors breaks on clustered data.** On a synthetic set of 100 tight
  clusters (10K x 128), that rule built a graph whose clusters were barely connected to each other: recall@10 was
  0.20 at ef=10 and only 0.95 at ef=320. Switching to the paper's heuristic (skip a candidate if it is closer to an
  already chosen neighbor than to the new node, so links point in different directions) raised it to 0.94 at
  ef=10 and 1.00 at ef=40.
- **Clearing the visited array on every search is O(n).** Each insert runs several layer searches, so allocating
  and zeroing a size-n array each time makes building quadratic. Searches now share one array of tags and bump an
  epoch counter instead, so starting a search costs O(1).

## Build and run
```bash
./scripts/get_data.sh                      # downloads SIFT-small (10K vectors) into data/
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure

./build/bench      data/siftsmall/siftsmall_base.fvecs data/siftsmall/siftsmall_query.fvecs data/siftsmall/siftsmall_groundtruth.ivecs
./build/hnsw_bench data/siftsmall/siftsmall_base.fvecs data/siftsmall/siftsmall_query.fvecs data/siftsmall/siftsmall_groundtruth.ivecs

pip install -r requirements-dev.txt
python scripts/hnswlib_baseline.py data/siftsmall/siftsmall   # reference numbers to beat
python scripts/make_filtered_workload.py data/siftsmall/siftsmall   # filtered benchmark + exact answers

# memory-bug checking build (run by CI on Linux)
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_SANITIZERS=ON && cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

## Layout
- `src/dataset.hpp`: reader for the TEXMEX `.fvecs` / `.ivecs` formats
- `src/brute_force.*`: exact k-nearest-neighbor search (ground-truth baseline)
- `src/hnsw.*`: HNSW index
- `bench/`: recall and throughput benchmarks
- `tests/`: correctness tests (run by CI on every push)
- `scripts/`: dataset download, hnswlib reference benchmark, filtered-workload generator, result plotting
