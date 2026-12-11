// HNSW implementation, Stage A: a single-layer navigable small world graph (layer 0 only).
// Stage B adds random levels and greedy descent through upper layers; the interface in hnsw.hpp already has
// them.
#include "hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <queue>

#include "brute_force.hpp"

HNSW::HNSW(std::size_t dim, std::size_t M, std::size_t ef_construction, unsigned seed)
    : dim_(dim),
      M_(M),
      M0_(2 * M),
      ef_construction_(ef_construction),
      level_mult_(1.0 / std::log(static_cast<double>(M))),
      rng_(seed) {}

int HNSW::random_level() { return 0; }  // Stage A: every node lives on layer 0 only

std::vector<std::pair<float, int>> HNSW::search_layer(const float* query,
                                                      const std::vector<int>& entry_points, std::size_t ef,
                                                      int layer) const {
    using P = std::pair<float, int>;  // (distance, id)
    // candidates: closest on top (min-heap), the next node to expand.
    // results: farthest on top (max-heap), so the worst of the best ef is cheap to check and drop.
    std::priority_queue<P, std::vector<P>, std::greater<P>> candidates;
    std::priority_queue<P> results;
    std::vector<char> visited(size(), 0);

    for (int e : entry_points) {
        visited[e] = 1;
        float d = l2_squared(query, vec(e), dim_);
        candidates.push({d, e});
        results.push({d, e});
    }

    while (!candidates.empty()) {
        auto [d, c] = candidates.top();
        candidates.pop();
        // Every remaining candidate is farther than our worst result: nothing better is reachable.
        if (results.size() >= ef && d > results.top().first) break;

        for (int n : links_[c][layer]) {
            if (visited[n]) continue;
            visited[n] = 1;
            float dn = l2_squared(query, vec(n), dim_);
            if (results.size() < ef || dn < results.top().first) {
                candidates.push({dn, n});
                results.push({dn, n});
                if (results.size() > ef) results.pop();
            }
        }
    }

    std::vector<P> out;
    out.reserve(results.size());
    while (!results.empty()) {
        out.push_back(results.top());
        results.pop();
    }
    std::reverse(out.begin(), out.end());  // closest first
    return out;
}

std::vector<int> HNSW::select_neighbors(const std::vector<std::pair<float, int>>& candidates,
                                        std::size_t m) const {
    std::vector<int> chosen;
    for (const auto& [dist_to_base, c] : candidates) {
        if (chosen.size() >= m) break;
        bool diverse = true;
        for (int s : chosen) {
            if (l2_squared(vec(c), vec(s), dim_) <
                dist_to_base) {  // c is "behind" a neighbor we already have
                diverse = false;
                break;
            }
        }
        if (diverse) chosen.push_back(c);
    }
    return chosen;
}

void HNSW::add(const float* v) {
    const int id = static_cast<int>(size());
    data_.insert(data_.end(), v, v + dim_);
    levels_.push_back(random_level());
    links_.emplace_back(1);  // one neighbor list: layer 0

    if (entry_point_ < 0) {  // first node: nothing to link to yet
        entry_point_ = id;
        max_level_ = 0;
        return;
    }

    // Find the closest existing nodes with a wide beam, then link to up to M of them (both directions).
    auto nearest = search_layer(vec(id), {entry_point_}, ef_construction_, 0);
    links_[id][0] = select_neighbors(nearest, M_);
    for (int n : links_[id][0]) {
        auto& theirs = links_[n][0];
        theirs.push_back(id);
        if (theirs.size() > M0_) {
            // Too many links: re-pick this node's neighbors with the same rule.
            const float* nv = vec(n);
            std::vector<std::pair<float, int>> cands;
            cands.reserve(theirs.size());
            for (int t : theirs) cands.push_back({l2_squared(nv, vec(t), dim_), t});
            std::sort(cands.begin(), cands.end());
            theirs = select_neighbors(cands, M0_);
        }
    }
}

std::vector<int> HNSW::search(const float* query, std::size_t k, std::size_t ef) const {
    if (entry_point_ < 0) return {};
    auto found = search_layer(query, {entry_point_}, std::max(ef, k), 0);
    std::vector<int> ids;
    ids.reserve(std::min(k, found.size()));
    for (std::size_t i = 0; i < found.size() && i < k; ++i) ids.push_back(found[i].second);
    return ids;
}
