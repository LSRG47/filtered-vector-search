// HNSW correctness tests: compare against exact brute-force search on random data.
// Run with: ctest --test-dir build --output-on-failure
#include <cstdio>
#include <random>
#include <unordered_set>
#include <vector>

#include "brute_force.hpp"
#include "hnsw.hpp"

static int failures = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("FAILED %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

static std::vector<float> gaussian(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g;
    std::vector<float> v(n * dim);
    for (float& x : v) x = g(rng);
    return v;
}

static void test_empty_index_returns_nothing() {
    HNSW index(4);
    float q[4] = {0, 0, 0, 0};
    CHECK(index.search(q, 5, 10).empty());
}

static void test_finds_exact_copy() {
    const std::size_t n = 300, dim = 8;
    auto base = gaussian(n, dim, 1);
    HNSW index(dim, 8, 64);
    for (std::size_t i = 0; i < n; ++i) index.add(base.data() + i * dim);
    CHECK(index.size() == n);
    for (int id : {0, 57, 299}) {
        auto found = index.search(base.data() + id * dim, 1, 32);
        CHECK(found.size() == 1 && found[0] == id);  // a stored vector is its own nearest neighbor
    }
}

static void test_recall_against_brute_force() {
    const std::size_t n = 3000, dim = 16, nq = 100, k = 10;
    auto base = gaussian(n, dim, 2);
    auto queries = gaussian(nq, dim, 3);
    HNSW index(dim, 16, 100);
    for (std::size_t i = 0; i < n; ++i) index.add(base.data() + i * dim);

    std::size_t hits = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        const float* query = queries.data() + q * dim;
        auto found = index.search(query, k, 100);
        CHECK(found.size() == k);
        auto exact = brute_force_knn(base.data(), n, dim, query, k);
        std::unordered_set<int> truth(exact.begin(), exact.end());
        for (int id : found) hits += truth.count(id);
        // Results come back closest first.
        for (std::size_t i = 1; i < found.size(); ++i)
            CHECK(l2_squared(query, base.data() + found[i - 1] * dim, dim) <=
                  l2_squared(query, base.data() + found[i] * dim, dim));
    }
    double recall = static_cast<double>(hits) / (nq * k);
    std::printf("recall@%zu at ef=100: %.3f\n", k, recall);
    CHECK(recall >= 0.9);
}

static void test_parallel_build_matches_quality() {
    const std::size_t n = 3000, dim = 16, nq = 100, k = 10;
    auto base = gaussian(n, dim, 4);
    auto queries = gaussian(nq, dim, 5);
    HNSW index(dim, 16, 100);
    index.add(base.data());  // one node first, then the rest in parallel
    index.add_batch(base.data() + dim, n - 1, 4);
    CHECK(index.size() == n);
    index.add(base.data());  // adding one by one still works afterwards
    CHECK(index.size() == n + 1);

    std::size_t hits = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        const float* query = queries.data() + q * dim;
        auto found = index.search(query, k, 100);
        auto exact = brute_force_knn(base.data(), n, dim, query, k);
        std::unordered_set<int> truth(exact.begin(), exact.end());
        for (int id : found) hits += truth.count(id == static_cast<int>(n) ? 0 : id);  // id n is a copy of 0
    }
    double recall = static_cast<double>(hits) / (nq * k);
    std::printf("parallel build (4 threads) recall@%zu at ef=100: %.3f\n", k, recall);
    CHECK(recall >= 0.9);
    for (int id : {1, 1500, 2999}) {
        auto found = index.search(base.data() + id * dim, 1, 32);
        CHECK(found.size() == 1 && found[0] == id);
    }
}

int main() {
    test_empty_index_returns_nothing();
    test_finds_exact_copy();
    test_recall_against_brute_force();
    test_parallel_build_matches_quality();
    if (failures == 0) std::printf("all HNSW tests passed\n");
    return failures == 0 ? 0 : 1;
}
