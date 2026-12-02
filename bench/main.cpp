// Usage: ./bench <base.fvecs> <query.fvecs> <groundtruth.ivecs> [k=10]
// Runs exact search on every query and reports recall@k against the dataset's ground truth, plus QPS.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

#include "brute_force.hpp"
#include "dataset.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s base.fvecs query.fvecs groundtruth.ivecs [k]\n", argv[0]);
        return 1;
    }
    const std::size_t k = argc > 4 ? std::atoi(argv[4]) : 10;
    auto base = load_vecs<float>(argv[1]);
    auto queries = load_vecs<float>(argv[2]);
    auto truth = load_vecs<int32_t>(argv[3]);
    std::printf("base %zu x %zu, queries %zu, k = %zu\n", base.rows, base.dim, queries.rows, k);

    std::size_t hits = 0;
    auto start = std::chrono::steady_clock::now();
    for (std::size_t q = 0; q < queries.rows; ++q) {
        auto found = brute_force_knn(base.data.data(), base.rows, base.dim, queries.row(q), k);
        std::unordered_set<int> expected(truth.row(q), truth.row(q) + k);
        for (int id : found) hits += expected.count(id);
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    std::printf("recall@%zu: %.4f\n", k, static_cast<double>(hits) / (queries.rows * k));
    std::printf("QPS: %.1f  (%.3f ms/query)\n", queries.rows / secs, 1000 * secs / queries.rows);
    return 0;
}
