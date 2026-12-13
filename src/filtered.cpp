#include "filtered.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <utility>

#include "brute_force.hpp"

double estimate_selectivity(std::size_t n, const Filter& pass, std::size_t samples) {
    if (n == 0) return 0.0;
    samples = std::min(samples, n);
    std::size_t hits = 0;
    for (std::size_t i = 0; i < samples; ++i) {
        // Evenly spaced ids (offset by half a step), so the estimate doesn't depend on insertion order
        // quirks.
        auto id = static_cast<int>((2 * i + 1) * n / (2 * samples));
        hits += pass(id) ? 1 : 0;
    }
    return static_cast<double>(hits) / samples;
}

std::vector<int> prefilter_search(const HNSW& index, const float* query, std::size_t k, const Filter& pass) {
    std::priority_queue<std::pair<float, int>> heap;  // worst of the best k on top
    const std::size_t n = index.size(), dim = index.dim();
    for (std::size_t i = 0; i < n; ++i) {
        const int id = static_cast<int>(i);
        if (!pass(id)) continue;
        float d = l2_squared(query, index.vector(id), dim);
        if (heap.size() < k) {
            heap.push({d, id});
        } else if (d < heap.top().first) {
            heap.pop();
            heap.push({d, id});
        }
    }
    std::vector<int> ids(heap.size());
    for (int j = static_cast<int>(heap.size()) - 1; j >= 0; --j) {
        ids[j] = heap.top().second;
        heap.pop();
    }
    return ids;
}

std::vector<int> postfilter_search(const HNSW& index, const float* query, std::size_t k, std::size_t ef,
                                   const Filter& pass, double overfetch) {
    const double s = std::max(estimate_selectivity(index.size(), pass), 1.0 / index.size());
    auto fetch = static_cast<std::size_t>(std::ceil(overfetch * k / s));
    fetch = std::min(std::max(fetch, std::max(ef, k)), index.size());
    std::vector<int> ids;
    for (int id : index.search(query, fetch, fetch)) {
        if (pass(id)) ids.push_back(id);
        if (ids.size() == k) break;
    }
    return ids;
}

std::vector<int> ingraph_search(const HNSW& index, const float* query, std::size_t k, std::size_t ef,
                                const Filter& pass) {
    return index.search_filtered(query, k, ef, pass);
}

AdaptivePlanner::Plan AdaptivePlanner::choose(std::size_t ef, const Filter& pass) const {
    const double n = static_cast<double>(index_.size());
    const double s = std::max(estimate_selectivity(index_.size(), pass, samples), 1.0 / n);
    const double prefilter_cost = n * check_cost + s * n;
    const double ingraph_cost = degree_ * static_cast<double>(ef) / s;
    return prefilter_cost <= ingraph_cost ? Plan::PreFilter : Plan::InGraph;
}

std::vector<int> AdaptivePlanner::search(const float* query, std::size_t k, std::size_t ef,
                                         const Filter& pass, Plan* chosen) const {
    ef = std::max(ef, k);
    Plan plan = choose(ef, pass);
    if (chosen) *chosen = plan;
    return plan == Plan::PreFilter ? prefilter_search(index_, query, k, pass)
                                   : ingraph_search(index_, query, k, ef, pass);
}
