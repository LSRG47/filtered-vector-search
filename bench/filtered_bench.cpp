// Usage: ./filtered_bench <prefix> [k=10] [M=16] [ef_construction=200]
//   e.g. ./build/filtered_bench data/sift/sift
// Needs the files written by scripts/make_filtered_workload.py next to the dataset.
// Builds one HNSW index, then compares filtered-search strategies at each filter selectivity:
// recall@k against the exact filtered answers, and queries per second (one thread).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_set>
#include <vector>

#include "dataset.hpp"
#include "filtered.hpp"
#include "hnsw.hpp"

using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <prefix> [k] [M] [ef_construction]\n", argv[0]);
        return 1;
    }
    const std::string prefix = argv[1];
    const std::size_t k = argc > 2 ? std::atoi(argv[2]) : 10;
    const std::size_t M = argc > 3 ? std::atoi(argv[3]) : 16;
    const std::size_t efc = argc > 4 ? std::atoi(argv[4]) : 200;

    auto base = load_vecs<float>(prefix + "_base.fvecs");
    auto labels = load_vecs<int32_t>(prefix + "_labels.ivecs");
    auto queries = load_vecs<float>(prefix + "_query.fvecs");
    std::printf("base %zu x %zu, k = %zu, M = %zu, ef_construction = %zu\n", base.rows, base.dim, k, M, efc);

    // Labels are integers in [0, 1000): prefix sums give the exact passing count for any range in O(1).
    std::vector<std::size_t> below(1001, 0);
    for (std::size_t i = 0; i < labels.rows; ++i) ++below[labels.data[i] + 1];
    for (int l = 1; l <= 1000; ++l) below[l] += below[l - 1];

    HNSW index(base.dim, M, efc);
    auto t = Clock::now();
    for (std::size_t i = 0; i < base.rows; ++i) index.add(base.row(i));
    std::printf("build: %.1f s\n", seconds_since(t));
    const AdaptivePlanner planner(index);

    for (const char* pct : {"50", "10", "1", "0p1"}) {
        auto filters = load_vecs<int32_t>(prefix + "_filter_s" + pct + ".ivecs");
        auto truth = load_vecs<int32_t>(prefix + "_filtered_gt_s" + pct + ".ivecs");
        const std::size_t nq = filters.rows;

        double passing = 0;
        for (std::size_t q = 0; q < nq; ++q) passing += below[filters.row(q)[1]] - below[filters.row(q)[0]];
        std::printf("\nselectivity %s%%: %.0f vectors pass per query on average, %zu queries\n", pct,
                    passing / nq, nq);
        std::printf("  %-12s %5s  %8s  %10s\n", "method", "ef", "recall", "QPS");

        // Runs one strategy over every query; returns (recall, QPS).
        auto run = [&](auto&& strategy) {
            std::size_t hits = 0, expected = 0;
            auto start = Clock::now();
            for (std::size_t q = 0; q < nq; ++q) {
                const int lo = filters.row(q)[0], hi = filters.row(q)[1];
                Filter pass = [&labels, lo, hi](int id) {
                    int l = labels.data[id];
                    return l >= lo && l < hi;
                };
                auto found = strategy(queries.row(q), pass);
                std::unordered_set<int> want;
                for (std::size_t j = 0; j < k && truth.row(q)[j] >= 0; ++j) want.insert(truth.row(q)[j]);
                expected += want.size();
                for (int id : found) hits += want.count(id);
            }
            double secs = seconds_since(start);
            return std::pair{expected ? static_cast<double>(hits) / expected : 1.0, nq / secs};
        };
        auto print = [](const char* name, std::size_t ef, std::pair<double, double> r) {
            if (ef)
                std::printf("  %-12s %5zu  %8.4f  %10.1f\n", name, ef, r.first, r.second);
            else
                std::printf("  %-12s %5s  %8.4f  %10.1f\n", name, "-", r.first, r.second);
        };

        print("pre-filter", 0,
              run([&](const float* qv, const Filter& f) { return prefilter_search(index, qv, k, f); }));
        for (std::size_t ef : {40, 160})
            print("post-filter", ef, run([&](const float* qv, const Filter& f) {
                      return postfilter_search(index, qv, k, ef, f);
                  }));
        for (std::size_t ef : {20, 40, 80, 160})
            print("in-graph", ef,
                  run([&](const float* qv, const Filter& f) { return ingraph_search(index, qv, k, ef, f); }));
        std::size_t pre_picks = 0, total = 0;
        for (std::size_t ef : {20, 40, 80, 160}) {
            print("adaptive", ef, run([&](const float* qv, const Filter& f) {
                      AdaptivePlanner::Plan plan;
                      auto r = planner.search(qv, k, ef, f, &plan);
                      pre_picks += plan == AdaptivePlanner::Plan::PreFilter;
                      ++total;
                      return r;
                  }));
        }
        std::printf("  adaptive chose pre-filter for %.0f%% of queries\n", 100.0 * pre_picks / total);
    }
    return 0;
}
