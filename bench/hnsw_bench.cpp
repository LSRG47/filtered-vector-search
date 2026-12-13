// Usage: ./hnsw_bench <base.fvecs> <query.fvecs> <groundtruth.ivecs> [k=10] [M=16] [ef_construction=200]
//                     [build_threads=1]
// Builds an HNSW index, then sweeps the query-time beam width (ef) and reports recall@k and QPS.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

#include "brute_force.hpp"
#include "dataset.hpp"
#include "hnsw.hpp"

using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(
            stderr,
            "usage: %s base.fvecs query.fvecs groundtruth.ivecs [k] [M] [ef_construction] [build_threads]\n",
            argv[0]);
        return 1;
    }
    const std::size_t k = argc > 4 ? std::atoi(argv[4]) : 10;
    const std::size_t M = argc > 5 ? std::atoi(argv[5]) : 16;
    const std::size_t efc = argc > 6 ? std::atoi(argv[6]) : 200;
    const unsigned threads = argc > 7 ? std::atoi(argv[7]) : 1;
    auto base = load_vecs<float>(argv[1]);
    auto queries = load_vecs<float>(argv[2]);
    auto truth = load_vecs<int32_t>(argv[3]);
    std::printf("base %zu x %zu, queries %zu, k = %zu, M = %zu, ef_construction = %zu\n", base.rows, base.dim,
                queries.rows, k, M, efc);

    // Brute-force speed, for comparison.
    // Time brute force on at most 100 queries: on 1M vectors, all 10K would take far too long.
    const std::size_t brute_n = std::min<std::size_t>(queries.rows, 100);
    auto t = Clock::now();
    for (std::size_t q = 0; q < brute_n; ++q)
        brute_force_knn(base.data.data(), base.rows, base.dim, queries.row(q), k);
    double brute_qps = brute_n / seconds_since(t);
    std::printf("brute force: %.1f QPS\n", brute_qps);

    // Build.
    HNSW index(base.dim, M, efc);
    t = Clock::now();
    if (threads > 1)
        index.add_batch(base.data.data(), base.rows, threads);
    else
        for (std::size_t i = 0; i < base.rows; ++i) index.add(base.row(i));
    std::printf("build: %.2f s (%.0f inserts/s, %u thread%s)\n\n", seconds_since(t),
                base.rows / seconds_since(t), threads, threads == 1 ? "" : "s");

    // Query sweep.
    std::printf("%6s  %8s  %10s  %8s\n", "ef", "recall", "QPS", "speedup");
    for (std::size_t ef : {10, 20, 40, 80, 160, 320}) {
        if (ef < k) continue;
        std::size_t hits = 0;
        t = Clock::now();
        for (std::size_t q = 0; q < queries.rows; ++q) {
            auto found = index.search(queries.row(q), k, ef);
            std::unordered_set<int> expected(truth.row(q), truth.row(q) + k);
            for (int id : found) hits += expected.count(id);
        }
        double qps = queries.rows / seconds_since(t);
        std::printf("%6zu  %8.4f  %10.1f  %7.1fx\n", ef, static_cast<double>(hits) / (queries.rows * k), qps,
                    qps / brute_qps);
    }
    return 0;
}
