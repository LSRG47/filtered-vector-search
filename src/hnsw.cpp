// HNSW implementation (Malkov & Yashunin).
// Every node lives on layer 0; a random few also live on higher layers, exponentially fewer per layer.
// Searches greedily descend the sparse upper layers to get close to the query fast, then do a wide beam
// search on layer 0.
#include "hnsw.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <queue>
#include <thread>

#include "brute_force.hpp"

HNSW::HNSW(std::size_t dim, std::size_t M, std::size_t ef_construction, unsigned seed)
    : dim_(dim),
      M_(M),
      M0_(2 * M),
      ef_construction_(ef_construction),
      level_mult_(1.0 / std::log(static_cast<double>(M))),
      rng_(seed) {}

int HNSW::random_level() {
    // P(level >= l) = M^-l: about 1 in 16 nodes reaches layer 1, 1 in 256 layer 2, ... (for M = 16).
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    double u = 1.0 - uniform(rng_);  // in (0, 1], so log(u) is finite
    return static_cast<int>(std::floor(-std::log(u) * level_mult_));
}

std::span<const int> HNSW::neighbors(int id, int layer) const {
    if (layer == 0) {
        const int* slot = layer0_.data() + static_cast<std::size_t>(id) * (M0_ + 1);
        return {slot + 1, static_cast<std::size_t>(slot[0])};
    }
    const auto& list = upper_[id][layer - 1];
    return {list.data(), list.size()};
}

void HNSW::set_neighbors(int id, int layer, const std::vector<int>& ids) {
    if (layer == 0) {
        int* slot = layer0_.data() + static_cast<std::size_t>(id) * (M0_ + 1);
        slot[0] = static_cast<int>(ids.size());  // callers never pass more than M0
        std::copy(ids.begin(), ids.end(), slot + 1);
    } else {
        upper_[id][layer - 1] = ids;
    }
}

void HNSW::Visited::start(std::size_t n) {
    if (tag.size() < n) tag.resize(n, 0);
    if (++epoch == 0) {  // counter wrapped around: clear once and start over
        std::fill(tag.begin(), tag.end(), 0);
        epoch = 1;
    }
}

void HNSW::read_neighbors(int id, int layer, std::vector<int>& out) const {
    std::unique_lock<SpinLock> lock;
    if (node_locks_) lock = std::unique_lock<SpinLock>(node_locks_[id]);
    auto adj = neighbors(id, layer);
    out.assign(adj.begin(), adj.end());
}

std::vector<std::pair<float, int>> HNSW::search_layer(const float* query,
                                                      const std::vector<int>& entry_points, std::size_t ef,
                                                      int layer, Visited& visited) const {
    using P = std::pair<float, int>;  // (distance, id)
    // candidates: closest on top (min-heap), the next node to expand.
    // results: farthest on top (max-heap), so the worst of the best ef is cheap to check and drop.
    std::priority_queue<P, std::vector<P>, std::greater<P>> candidates;
    std::priority_queue<P> results;

    visited.start(size());
    std::vector<int> buffer;  // neighbor copy, only used during a parallel build

    for (int e : entry_points) {
        visited.tag[e] = visited.epoch;
        float d = l2_squared(query, vec(e), dim_);
        candidates.push({d, e});
        results.push({d, e});
    }

    while (!candidates.empty()) {
        auto [d, c] = candidates.top();
        candidates.pop();
        // Every remaining candidate is farther than our worst result: nothing better is reachable.
        if (results.size() >= ef && d > results.top().first) break;

        std::span<const int> adj;
        if (node_locks_) {  // another thread may be rewriting c's links: copy them under its lock
            read_neighbors(c, layer, buffer);
            adj = buffer;
        } else {
            adj = neighbors(c, layer);
        }
        for (std::size_t i = 0; i < adj.size(); ++i) {
            // Ask the CPU to start loading the next neighbor's vector while we compute this one's distance.
            if (i + 1 < adj.size()) __builtin_prefetch(vec(adj[i + 1]));
            int n = adj[i];
            if (visited.tag[n] == visited.epoch) continue;
            visited.tag[n] = visited.epoch;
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
    layer0_.resize(layer0_.size() + M0_ + 1, 0);  // empty layer-0 slot (count = 0)
    upper_.emplace_back(levels_.back());          // one list per layer above 0 that this node lives on
    insert(id, visited_, false);
}

void HNSW::add_batch(const float* vecs, std::size_t n, unsigned threads) {
    if (n == 0) return;
    // Grow every array to its final size first: nothing may reallocate while threads are reading it.
    const std::size_t first = size(), total = first + n;
    data_.insert(data_.end(), vecs, vecs + n * dim_);
    for (std::size_t i = 0; i < n; ++i) levels_.push_back(random_level());  // in order: same levels every run
    layer0_.resize(total * (M0_ + 1), 0);
    for (std::size_t i = first; i < total; ++i) upper_.emplace_back(levels_[i]);

    std::size_t next_id = first;
    if (entry_point_ < 0) insert(static_cast<int>(next_id++), visited_, false);  // the graph needs a start

    threads = std::max(1u, threads);
    if (threads == 1) {
        for (; next_id < total; ++next_id) insert(static_cast<int>(next_id), visited_, false);
        return;
    }
    node_locks_ = std::make_unique<SpinLock[]>(total);
    std::atomic<std::size_t> next{next_id};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            Visited visited;  // per thread
            for (std::size_t id; (id = next.fetch_add(1)) < total;)
                insert(static_cast<int>(id), visited, true);
        });
    }
    for (auto& th : pool) th.join();
    node_locks_.reset();  // back to lock-free single-threaded mode
}

void HNSW::insert(int id, Visited& visited, bool parallel) {
    const int level = levels_[id];
    // Read the entry point under its lock. A node that will become the new top of the graph keeps the lock
    // for its whole insert, so two threads can't both install themselves as the entry point.
    std::unique_lock<std::mutex> entry_guard;
    if (parallel) entry_guard = std::unique_lock<std::mutex>(entry_lock_);
    const int entry_point = entry_point_, top = max_level_;
    if (parallel && level <= top) entry_guard.unlock();

    if (entry_point < 0) {  // first node: nothing to link to yet
        entry_point_ = id;
        max_level_ = level;
        return;
    }

    // 1. Above the new node's top layer: greedy walk (beam of 1) toward it, just to find a good starting
    // point.
    std::vector<int> entry = {entry_point};
    for (int layer = top; layer > level; --layer)
        entry = {search_layer(vec(id), entry, 1, layer, visited).front().second};

    // 2. On each layer the node lives on (top down): find its nearest nodes, link to up to M of them.
    std::vector<int> theirs;
    for (int layer = std::min(level, top); layer >= 0; --layer) {
        auto nearest = search_layer(vec(id), entry, ef_construction_, layer, visited);
        const std::size_t cap = layer == 0 ? M0_ : M_;  // layer 0 is denser: 2M links
        const std::vector<int> mine = select_neighbors(nearest, M_);
        {
            std::unique_lock<SpinLock> lock;
            if (parallel) lock = std::unique_lock<SpinLock>(node_locks_[id]);
            set_neighbors(id, layer, mine);
        }
        for (int n : mine) {
            std::unique_lock<SpinLock> lock;  // only ever one node lock held at a time: no deadlocks
            if (parallel) lock = std::unique_lock<SpinLock>(node_locks_[n]);
            auto current = neighbors(n, layer);
            theirs.assign(current.begin(), current.end());
            theirs.push_back(id);
            if (theirs.size() > cap) {
                // Too many links: re-pick this node's neighbors with the same rule.
                const float* nv = vec(n);
                std::vector<std::pair<float, int>> cands;
                cands.reserve(theirs.size());
                for (int t : theirs) cands.push_back({l2_squared(nv, vec(t), dim_), t});
                std::sort(cands.begin(), cands.end());
                theirs = select_neighbors(cands, cap);
            }
            set_neighbors(n, layer, theirs);
        }
        // The nearest nodes found here are the starting points one layer down.
        entry.clear();
        for (const auto& [dist, n] : nearest) {
            (void)dist;
            entry.push_back(n);
        }
    }

    if (level > top) {  // new tallest node: searches start here from now on (entry lock still held)
        entry_point_ = id;
        max_level_ = level;
    }
}

double HNSW::average_degree0() const {
    if (size() == 0) return 0.0;
    std::size_t total = 0;
    for (std::size_t id = 0; id < size(); ++id) total += neighbors(static_cast<int>(id), 0).size();
    return static_cast<double>(total) / size();
}

int HNSW::descend(const float* query, Visited& visited) const {
    int entry = entry_point_;
    for (int layer = max_level_; layer > 0; --layer)
        entry = search_layer(query, {entry}, 1, layer, visited).front().second;
    return entry;
}

std::vector<int> HNSW::search(const float* query, std::size_t k, std::size_t ef) const {
    if (entry_point_ < 0) return {};
    // Greedy descent through the upper layers, then a wide beam search on layer 0.
    auto found = search_layer(query, {descend(query, visited_)}, std::max(ef, k), 0, visited_);

    std::vector<int> ids;
    ids.reserve(std::min(k, found.size()));
    for (std::size_t i = 0; i < found.size() && i < k; ++i) ids.push_back(found[i].second);
    return ids;
}

std::vector<std::pair<float, int>> HNSW::search_layer0_filtered(const float* query, int entry, std::size_t ef,
                                                                const Filter& pass) const {
    using P = std::pair<float, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> candidates;  // every node we may walk through
    std::priority_queue<P> results;                                      // passing nodes only, worst on top

    Visited& visited = visited_;
    visited.start(size());
    visited.tag[entry] = visited.epoch;
    float d0 = l2_squared(query, vec(entry), dim_);
    candidates.push({d0, entry});
    if (pass(entry)) results.push({d0, entry});

    while (!candidates.empty()) {
        auto [d, c] = candidates.top();
        candidates.pop();
        // Same stopping rule as the unfiltered search, but measured against the worst *passing* result.
        if (results.size() >= ef && d > results.top().first) break;

        auto adj = neighbors(c, 0);
        for (std::size_t i = 0; i < adj.size(); ++i) {
            if (i + 1 < adj.size()) __builtin_prefetch(vec(adj[i + 1]));
            int n = adj[i];
            if (visited.tag[n] == visited.epoch) continue;
            visited.tag[n] = visited.epoch;
            float dn = l2_squared(query, vec(n), dim_);
            if (results.size() < ef || dn < results.top().first) {
                candidates.push({dn, n});  // walk through it either way
                if (pass(n)) {
                    results.push({dn, n});
                    if (results.size() > ef) results.pop();
                }
            }
        }
    }

    std::vector<P> out;
    out.reserve(results.size());
    while (!results.empty()) {
        out.push_back(results.top());
        results.pop();
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<int> HNSW::search_filtered(const float* query, std::size_t k, std::size_t ef,
                                       const Filter& pass) const {
    if (entry_point_ < 0) return {};
    auto found = search_layer0_filtered(query, descend(query, visited_), std::max(ef, k), pass);
    std::vector<int> ids;
    for (std::size_t i = 0; i < found.size() && i < k; ++i) ids.push_back(found[i].second);
    return ids;
}
