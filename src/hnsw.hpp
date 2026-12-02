// Hierarchical Navigable Small World graph for approximate nearest neighbor search.
// Paper: Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search
// using Hierarchical Navigable Small World graphs" (2016).
#pragma once
#include <cstddef>
#include <random>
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

    std::size_t size() const { return levels_.size(); }

private:
    // Beam search on one layer, starting from entry_points.
    // Returns up to ef (distance, id) pairs, closest first.
    std::vector<std::pair<float, int>> search_layer(const float* query, const std::vector<int>& entry_points,
                                                    std::size_t ef, int layer) const;

    // Random top layer for a new node (exponentially fewer nodes on higher layers).
    int random_level();

    const float* vec(int id) const { return data_.data() + static_cast<std::size_t>(id) * dim_; }

    std::size_t dim_, M_, M0_, ef_construction_;
    double level_mult_;
    std::mt19937 rng_;
    std::vector<float> data_;                           // every vector, row-major
    std::vector<int> levels_;                           // levels_[id] = top layer of node id
    std::vector<std::vector<std::vector<int>>> links_;  // links_[id][layer] = neighbor ids
    int entry_point_ = -1;                              // node where every search starts
    int max_level_ = -1;                                // top layer of the whole graph
};
