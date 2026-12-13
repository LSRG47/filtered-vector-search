// Filtered search tests: every strategy returns only passing ids, and recall is checked against exact
// answers.
#include <algorithm>
#include <cstdio>
#include <random>
#include <unordered_set>
#include <vector>

#include "brute_force.hpp"
#include "filtered.hpp"
#include "hnsw.hpp"

static int failures = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("FAILED %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

constexpr std::size_t N = 4000, DIM = 16, K = 10;

struct Fixture {
    std::vector<float> base, queries;
    std::vector<int> labels;
    HNSW index{DIM, 16, 100};
    Fixture() {
        std::mt19937 rng(11);
        std::normal_distribution<float> g;
        std::uniform_int_distribution<int> label(0, 99);
        base.resize(N * DIM);
        queries.resize(50 * DIM);
        for (float& x : base) x = g(rng);
        for (float& x : queries) x = g(rng);
        for (std::size_t i = 0; i < N; ++i) labels.push_back(label(rng));
        for (std::size_t i = 0; i < N; ++i) index.add(base.data() + i * DIM);
    }
    // Exact filtered answer, the slow obvious way.
    std::vector<int> exact(const float* q, int lo, int hi) const {
        std::vector<std::pair<float, int>> all;
        for (std::size_t i = 0; i < N; ++i)
            if (labels[i] >= lo && labels[i] < hi)
                all.push_back({l2_squared(q, base.data() + i * DIM, DIM), (int)i});
        std::sort(all.begin(), all.end());
        std::vector<int> ids;
        for (std::size_t i = 0; i < all.size() && i < K; ++i) ids.push_back(all[i].second);
        return ids;
    }
};

static double recall(const Fixture& f, int lo, int hi, auto&& strategy) {
    std::size_t hits = 0, expected = 0;
    for (std::size_t q = 0; q < 50; ++q) {
        const float* qv = f.queries.data() + q * DIM;
        Filter pass = [&](int id) { return f.labels[id] >= lo && f.labels[id] < hi; };
        auto found = strategy(qv, pass);
        for (int id : found) CHECK(pass(id));  // never returns a failing id
        auto want = f.exact(qv, lo, hi);
        std::unordered_set<int> truth(want.begin(), want.end());
        expected += truth.size();
        for (int id : found) hits += truth.count(id);
    }
    return expected ? static_cast<double>(hits) / expected : 1.0;
}

int main() {
    Fixture f;
    // Broad filter (50% pass) and selective filter (2% pass).
    for (auto [lo, hi] : {std::pair{0, 50}, std::pair{10, 12}}) {
        double pre = recall(
            f, lo, hi, [&](const float* q, const Filter& p) { return prefilter_search(f.index, q, K, p); });
        double in = recall(f, lo, hi, [&](const float* q, const Filter& p) {
            return ingraph_search(f.index, q, K, 100, p);
        });
        double ad = recall(f, lo, hi, [&](const float* q, const Filter& p) {
            return AdaptivePlanner(f.index).search(q, K, 100, p);
        });
        double post = recall(f, lo, hi, [&](const float* q, const Filter& p) {
            return postfilter_search(f.index, q, K, 100, p);
        });
        std::printf("filter [%d, %d): pre %.3f  in-graph %.3f  adaptive %.3f  post %.3f\n", lo, hi, pre, in,
                    ad, post);
        CHECK(pre == 1.0);  // pre-filter is exact
        CHECK(in >= 0.9);
        CHECK(ad >= 0.9);
    }
    // The planner scans when few vectors pass and walks the graph when many do.
    AdaptivePlanner planner(f.index);
    CHECK(planner.choose(40, [&](int id) { return f.labels[id] == 7; }) == AdaptivePlanner::Plan::PreFilter);
    CHECK(planner.choose(40, [&](int id) { return f.labels[id] < 90; }) == AdaptivePlanner::Plan::InGraph);
    // Selectivity estimate is close for a 30% filter.
    double s = estimate_selectivity(N, [&](int id) { return f.labels[id] < 30; });
    CHECK(s > 0.25 && s < 0.35);
    // A filter nothing passes returns nothing.
    Filter none = [](int) { return false; };
    CHECK(prefilter_search(f.index, f.queries.data(), K, none).empty());
    CHECK(ingraph_search(f.index, f.queries.data(), K, 40, none).empty());
    if (failures == 0) std::printf("all filtered-search tests passed\n");
    return failures == 0 ? 0 : 1;
}
