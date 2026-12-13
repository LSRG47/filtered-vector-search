// Hierarchical Navigable Small World graph for approximate nearest neighbor search.
// Paper: Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search
// using Hierarchical Navigable Small World graphs" (2016).
#pragma once
#include <cstddef>
#include <functional>
#include <random>
#include <span>
#include <utility>
#include <vector>

class HNSW {
public:
    // dim: vector length. M: links per node on upper layers (layer 0 gets 2*M).
    // ef_construction: beam width used while inserting (bigger = better graph, slower build).
    HNSW(std::size_t dim, std::size_t M = 16, std::size_t ef_construction = 200, unsigned seed = 42);

    // Insert a vector. Its id is the number of vectors added before it (0, 1, 2, ...).
    void add(const float* vec);

    // Approximate k nearest neighbors, closest first. ef = beam width at query time (ef >= k).
    std::vector<int> search(const float* query, std::size_t k, std::size_t ef) const;

    // Filtered k nearest neighbors: only ids where pass(id) is true are returned.
    // The filter is applied during the layer-0 walk: the search may step through nodes that fail the filter
    // (so the graph stays connected), but only passing nodes count toward the ef best results.
    using Filter = std::function<bool(int)>;
    std::vector<int> search_filtered(const float* query, std::size_t k, std::size_t ef,
                                     const Filter& pass) const;

    std::size_t size() const { return levels_.size(); }
    std::size_t dim() const { return dim_; }
    const float* vector(int id) const { return vec(id); }
    double average_degree0() const;  // average number of layer-0 links per node

private:
    // Beam search on one layer, starting from entry_points.
    // Returns up to ef (distance, id) pairs, closest first.
    std::vector<std::pair<float, int>> search_layer(const float* query, const std::vector<int>& entry_points,
                                                    std::size_t ef, int layer) const;

    // search_layer for layer 0 with a filter (see search_filtered).
    std::vector<std::pair<float, int>> search_layer0_filtered(const float* query, int entry, std::size_t ef,
                                                              const Filter& pass) const;

    // Greedy descent through the upper layers: the layer-0 node to start a search from.
    int descend(const float* query) const;

    // Pick up to m neighbors from candidates (sorted closest first), preferring ones in different directions:
    // a candidate is skipped if it is closer to an already chosen neighbor than to the base vector.
    // This keeps the graph connected across clusters (the paper's "heuristic" neighbor selection).
    std::vector<int> select_neighbors(const std::vector<std::pair<float, int>>& candidates,
                                      std::size_t m) const;

    // Random top layer for a new node (exponentially fewer nodes on higher layers).
    int random_level();

    const float* vec(int id) const { return data_.data() + static_cast<std::size_t>(id) * dim_; }

    // Neighbor ids of node id on a layer. Layer 0 lives in one flat array (see layer0_); upper layers are
    // rare (about 1 in 16 nodes) and small, so they keep simple per-node lists.
    std::span<const int> neighbors(int id, int layer) const;
    void set_neighbors(int id, int layer, const std::vector<int>& ids);

    std::size_t dim_, M_, M0_, ef_construction_;
    double level_mult_;
    std::mt19937 rng_;
    std::vector<float> data_;  // every vector, row-major
    std::vector<int> levels_;  // levels_[id] = top layer of node id
    // Layer 0, where searches spend nearly all their time: node id owns slots [id * (M0 + 1), (id + 1) * (M0
    // + 1)), a count followed by up to M0 neighbor ids. One contiguous block instead of a vector per node
    // means reading a node's neighbors touches one cache line or two instead of chasing pointers around the
    // heap.
    std::vector<int> layer0_;
    std::vector<std::vector<std::vector<int>>> upper_;  // upper_[id][layer - 1] = neighbor ids on layers >= 1
    int entry_point_ = -1;                              // node where every search starts
    int max_level_ = -1;                                // top layer of the whole graph

    // Visited marks for search_layer, reused across calls: a node counts as visited when its tag equals the
    // current epoch, so starting a new search is just ++epoch instead of clearing an array of size n.
    // (mutable: search is logically const. Not thread-safe; parallel search will need one per thread.)
    mutable std::vector<unsigned> visited_tag_;
    mutable unsigned epoch_ = 0;
};
