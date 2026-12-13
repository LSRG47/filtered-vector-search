# Filtered Vector Search

A vector search engine written from scratch in C++, built for **filtered** nearest-neighbor queries
("the 10 most similar items *where category = shoes and price < 50*"), benchmarked against hnswlib.

**Status:** HNSW from scratch answers 1.6-2.0x more queries per second than hnswlib on SIFT1M at the same recall and builds about 2x faster (87 s with 8 threads), and an adaptive filtered-search planner keeps recall >= 0.988 and at least 365 queries/s at every filter selectivity, where each fixed strategy collapses somewhere.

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
| 4b. Multithreaded build (per-node locks, ThreadSanitizer-checked in CI) | Done |
| 5. Filtered search: pre/post-filter baselines, in-graph filtering, adaptive planner | Done |
| 6. Product quantization, on-disk index, server | Stretch |

## Results
**HNSW from scratch vs. hnswlib on SIFT1M** (1M vectors x 128 dims, 10K queries, recall@10, same parameters:
M=16, ef_construction=200, Apple Silicon laptop with 8 cores). Queries run on one thread for both; hnswlib gets
all queries in a single call so its Python wrapper adds no per-query overhead.

| ef | recall (this project / hnswlib) | QPS, this project | QPS, hnswlib | this project vs. hnswlib |
|---|---|---|---|---|
| 10 | 0.708 / 0.711 | 26,248 | 13,352 | 1.97x |
| 40 | 0.927 / 0.928 | 10,029 | 6,379 | 1.57x |
| 80 | 0.974 / 0.975 | 6,294 | 3,816 | 1.65x |
| 160 | 0.993 / 0.993 | 3,514 | 2,114 | 1.66x |
| 320 | 0.998 / 0.998 | 1,987 | 1,180 | 1.68x |

| index build | this project | hnswlib | this project vs. hnswlib |
|---|---|---|---|
| 1 thread | 316 s | 557-646 s (two runs) | 1.8-2.0x |
| 8 threads | 87 s | 168 s | 1.94x |

Recall matches hnswlib within 0.003 at every setting while answering 1.6-2.0x more queries per second, and the
index builds about 2x faster on one thread or eight. The parallel build is 3.6x faster than its own
single-threaded build on this 8-core laptop (a mix of performance and efficiency cores) and reaches the same
recall. On this machine hnswlib runs its plain C++ distance loop (its hand-written SIMD paths target x86
SSE/AVX), so the gap on x86 would likely be smaller. Raw outputs are in `results/sift1m/`; the laptop ran each
benchmark back to back, so expect a few percent of run-to-run noise.

![Recall vs QPS on SIFT1M](docs/recall_qps_sift1m.png)

### What made it fast
The first working version (`this_project_v1` in the chart) already matched hnswlib. Three changes, none of which
alter the graph or the recall, made it 1.5-1.9x faster:
1. **SIMD-friendly distance loop:** 16 independent running sums instead of one, so the compiler can use vector
   registers (NEON / AVX) without reordering float additions. The biggest single win.
2. **Flat layer-0 storage:** every node's layer-0 neighbor list lives in one contiguous array (count + up to 2M
   ids) instead of a vector per node, so expanding a node reads one or two cache lines instead of chasing pointers.
3. **Prefetching:** while computing one neighbor's distance, the next neighbor's vector is already being loaded.

**Parallel build.** `add_batch(vectors, n, threads)` grows every array to its final size up front (so nothing
reallocates under a running thread) and draws all levels in order, then threads claim ids from an atomic counter.
Each node's neighbor lists are guarded by a tiny spin lock; a thread holds at most one node lock at a time, so
there are no deadlocks. Each thread has its own visited tags. A ThreadSanitizer build runs the parallel test in CI.

## Filtered search results
Each SIFT1M vector gets a random integer label in [0, 1000); each query asks for its 10 nearest neighbors among
vectors whose label falls in a range. The range width sets the selectivity: the share of vectors that pass. 1,000
queries per selectivity, scored against exact filtered answers. Graph strategies at ef=80 (post-filter at 160):

| vectors that pass | pre-filter | post-filter | in-graph | **adaptive** |
|---|---|---|---|---|
| 50% (500K) | 77 QPS, 1.000 | 3,239 QPS, 0.988 | 3,593 QPS, 0.988 | **3,408 QPS, 0.988** |
| 10% (100K) | 86, 1.000 | 2,919, 0.972 | 943, 0.999 | **941, 0.999** |
| 1% (10K) | 370, 1.000 | 353, 0.987 | 138, 1.000 | **365, 1.000** |
| 0.1% (1K) | 838, 1.000 | 4.2, 0.947 | 20.4, 1.000 | **834, 1.000** |
| **worst case** | 77 | 4.2 (and 0.947 recall) | 20.4 | **365** |

- **Pre-filter** (scan everything that passes) is exact but slow when many vectors pass: 77 QPS at 50%.
- **Post-filter** (normal search, over-fetch, drop failures) is fast for broad filters, but when 0.1% pass it has to
  fetch ~20K candidates per query: 4 QPS, and it still misses answers.
- **In-graph** (walk through every node, keep only passing ones) stays accurate, but the walk has to expand about
  ef / selectivity nodes, so it slows 175x from 50% to 0.1%.
- **Adaptive** estimates each filter's selectivity from 1,024 sampled ids and compares two cost estimates, counted in
  distance computations: pre-filter ~ n x 0.05 + s x n, in-graph ~ (average degree) x ef / s. It lands within 6%
  of the fastest strategy that matches its recall at every selectivity, and its worst case (365 QPS) is 4.7x pre-filter's, 18x
  in-graph's and 87x post-filter's. At 1% it mixes plans per query (76% pre-filter).

![Filtered search on SIFT1M](docs/filtered_sift1m.png)

Full output: `results/sift1m/filtered.txt`. Reproduce with `python scripts/make_filtered_workload.py data/sift/sift`
then `./build/filtered_bench data/sift/sift`.

## Problems I hit
- **Linking each new node to its M closest neighbors breaks on clustered data.** On a synthetic set of 100 tight
  clusters (10K x 128), that rule built a graph whose clusters were barely connected to each other: recall@10 was
  0.20 at ef=10 and only 0.95 at ef=320. Switching to the paper's heuristic (skip a candidate if it is closer to an
  already chosen neighbor than to the new node, so links point in different directions) raised it to 0.94 at
  ef=10 and 1.00 at ef=40.
- **Clearing the visited array on every search is O(n).** Each insert runs several layer searches, so allocating
  and zeroing a size-n array each time makes building quadratic. Searches now share one array of tags and bump an
  epoch counter instead, so starting a search costs O(1).

- **Post-filter's recall stops improving with ef.** It fetches max(ef, 2k / selectivity) results, so at 10%
  selectivity raising ef from 40 to 160 doesn't change what it fetches (recall stays 0.972). Raising the
  over-fetch factor would fix recall, at the cost of fetching (and computing distances for) more candidates.
- **One fixed passing-count threshold for the planner was wrong at some ef.** A first version switched to
  pre-filter below 20K passing vectors, which picked the slower plan at 10% selectivity on a 50K test set. The cost
  model above accounts for ef and the graph's degree instead.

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

./build/hnsw_bench <base> <query> <groundtruth> 10 16 200 8   # last argument: build threads

# memory-bug checking build (run by CI on Linux; CI also runs a ThreadSanitizer build with -DENABLE_TSAN=ON)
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
