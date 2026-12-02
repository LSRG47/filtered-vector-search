# Filtered Vector Search

A vector search engine written from scratch in C++, built for **filtered** nearest-neighbor queries
("the 10 most similar items *where category = shoes and price < 50*"), benchmarked against hnswlib.

**Status:** In progress. Exact-search baseline, benchmark harness, tests and CI are done; HNSW is next.

## Why filtered search
Plain approximate nearest-neighbor search is well covered by HNSW. Adding filters breaks the usual approaches:
- **Pre-filtering** (filter first, then search the survivors exactly) is slow when many items pass the filter.
- **Post-filtering** (search, then drop results that fail the filter) loses recall when few items pass.

This project measures both baselines across filter selectivities, then designs an approach that does better.

## Roadmap
| Milestone | Status |
|---|---|
| 1. Data loader, exact (brute-force) search, recall/QPS benchmark, tests, CI | Done |
| 2. HNSW from scratch | In progress |
| 3. Benchmark vs hnswlib on SIFT | Planned |
| 4. Performance: SIMD distances, memory layout, multithreading | Planned |
| 5. Filtered search: pre/post-filter baselines, then a filter-aware method | Planned |
| 6. Product quantization, on-disk index, server | Stretch |

## Results
_HNSW numbers coming with milestone 2. Reference curve from hnswlib on SIFT-small:_

![Recall vs QPS](docs/recall_qps.png)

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
- `src/hnsw.*`: HNSW index (in progress)
- `bench/`: recall and throughput benchmarks
- `tests/`: correctness tests (run by CI on every push)
- `scripts/`: dataset download, hnswlib reference benchmark, filtered-workload generator, result plotting
