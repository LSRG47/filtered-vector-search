// Filtered nearest-neighbor search strategies on top of an HNSW index.
//
//   pre-filter:   find every vector that passes, then search those exactly. Always correct; cost grows with
//                 the number that pass, so it's fast for selective filters and slow for broad ones.
//   post-filter:  run a normal HNSW search for more than k results, then drop the ones that fail. Fast, but
//                 the right answers may never make it into the fetched set when few vectors pass.
//   in-graph:     walk the graph as usual but only keep passing nodes as results (HNSW::search_filtered).
//                 Fast and accurate for broad filters; the walk gets long when very few nodes pass.
//   adaptive:     estimate the filter's selectivity from a small sample of ids, then pick pre-filter or
//                 in-graph per query, like a database query planner choosing a plan from row estimates.
#pragma once
#include <cstddef>
#include <vector>

#include "hnsw.hpp"

using Filter = HNSW::Filter;

// Fraction of ids that pass, estimated from `samples` evenly spaced ids.
double estimate_selectivity(std::size_t n, const Filter& pass, std::size_t samples = 1024);

std::vector<int> prefilter_search(const HNSW& index, const float* query, std::size_t k, const Filter& pass);

// Fetches max(ef, overfetch * k / selectivity) results (capped at n), then filters them.
std::vector<int> postfilter_search(const HNSW& index, const float* query, std::size_t k, std::size_t ef,
                                   const Filter& pass, double overfetch = 2.0);

std::vector<int> ingraph_search(const HNSW& index, const float* query, std::size_t k, std::size_t ef,
                                const Filter& pass);

// Picks pre-filter or in-graph per query with a small cost model, counted in distance computations:
//   pre-filter  ~ n * check_cost + s * n        (test every id, compute a distance for each one that passes)
//   in-graph    ~ degree * ef / s               (the walk keeps going until it has seen ef passing nodes, so
//   it
//                                                expands about ef / s nodes, each costing ~degree distances)
// where s is the filter's selectivity estimated from a sample of ids and degree is the index's average
// layer-0 degree. Broad filters favor the graph; selective ones favor scanning the few vectors that pass.
struct AdaptivePlanner {
    double check_cost = 0.05;  // one filter check, relative to one distance computation
    std::size_t samples = 1024;

    enum class Plan { PreFilter, InGraph };
    explicit AdaptivePlanner(const HNSW& index) : index_(index), degree_(index.average_degree0()) {}
    Plan choose(std::size_t ef, const Filter& pass) const;
    std::vector<int> search(const float* query, std::size_t k, std::size_t ef, const Filter& pass,
                            Plan* chosen = nullptr) const;

private:
    const HNSW& index_;
    double degree_;
};
