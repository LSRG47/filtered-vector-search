# Filtered Vector Search

A vector search engine written from scratch in C++, built for **filtered** nearest-neighbor queries
("the 10 most similar items *where category = shoes and price < 50*"), benchmarked against hnswlib.

**Status:** In progress. HNSW from scratch is 1.5-1.9x faster than hnswlib on SIFT1M at the same recall; filtered search is in progress.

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
| 3. Benchmark vs hnswlib on SIFT1M | Done |
| 4. Performance: SIMD-friendly distances, flat layer-0 layout, prefetching | Done |
| 4b. Multithreaded build | Planned |
| 5. Filtered search: pre/post-filter baselines, in-graph filtering, adaptive planner | In progress |
| 6. Product quantization, on-disk index, server | Stretch |

## Results
**HNSW from scratch vs. hnswlib on SIFT1M** (1M vectors x 128 dims, 10K queries, recall@10, same parameters:
M=16, ef_construction=200, one thread, Apple Silicon laptop):

| ef | recall (both) | QPS, this project | QPS, hnswlib | this project vs. hnswlib |
|---|---|---|---|---|
| 10 | 0.708 / 0.711 | 26,248 | 14,092 | 1.86x |
| 40 | 0.927 / 0.928 | 10,029 | 6,803 | 1.47x |
| 80 | 0.974 / 0.975 | 6,294 | 3,354 | 1.88x |
| 160 | 0.993 / 0.993 | 3,514 | 1,989 | 1.77x |
| 320 | 0.998 / 0.998 | 1,987 | 1,206 | 1.65x |
| **build** | | **316 s** | **557 s** | **1.76x** |

Recall matches hnswlib within 0.003 at every setting while answering 1.5-1.9x more queries per second and building
the index 1.76x faster. On this machine hnswlib runs its plain C++ distance loop (its hand-written SIMD paths
target x86 SSE/AVX), so the gap on x86 would likely be smaller. Raw outputs are in `results/sift1m/`.

![Recall vs QPS on SIFT1M](docs/recall_qps_sift1m.png)

### What made it fast
The first working version (`this_project_v1` in the chart) already matched hnswlib. Three changes, none of which
alter the graph or the recall, made it 1.5-1.9x faster:
1. **SIMD-friendly distance loop:** 16 independent running sums instead of one, so the compiler can use vector
   registers (NEON / AVX) without reordering float additions. The biggest single win.
2. **Flat layer-0 storage:** every node's layer-0 neighbor list lives in one contiguous array (count + up to 2M
   ids) instead of a vector per node, so expanding a node reads one or two cache lines instead of chasing pointers.
3. **Prefetching:** while computing one neighbor's distance, the next neighbor's vector is already being loaded.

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
./build/filtered_bench data/siftsmall/siftsmall                    # compare filtered strategies

# memory-bug checking build (run by CI on Linux)
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_SANITIZERS=ON && cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

## Layout
- `src/dataset.hpp`: reader for the TEXMEX `.fvecs` / `.ivecs` formats
- `src/brute_force.*`: exact k-nearest-neighbor search (ground-truth baseline)
- `src/hnsw.*`: HNSW index (plus in-graph filtered search)
- `src/filtered.*`: filtered-search strategies (pre-filter, post-filter, in-graph) and the adaptive planner
- `bench/`: recall and throughput benchmarks
- `tests/`: correctness tests (run by CI on every push)
- `scripts/`: dataset download, hnswlib reference benchmark, filtered-workload generator, result plotting
