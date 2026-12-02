// HNSW implementation: in progress (Milestone 2).
// The interface is fixed in hnsw.hpp; these stubs keep the project building until the algorithm is written.
#include "hnsw.hpp"

#include <cmath>

HNSW::HNSW(std::size_t dim, std::size_t M, std::size_t ef_construction, unsigned seed)
    : dim_(dim),
      M_(M),
      M0_(2 * M),
      ef_construction_(ef_construction),
      level_mult_(1.0 / std::log(static_cast<double>(M))),
      rng_(seed) {}

int HNSW::random_level() { return 0; }

std::vector<std::pair<float, int>> HNSW::search_layer(const float*, const std::vector<int>&, std::size_t,
                                                      int) const {
    return {};  // TODO: beam search on one layer
}

void HNSW::add(const float* v) {
    // TODO: connect the new node into the graph. For now it is only stored.
    data_.insert(data_.end(), v, v + dim_);
    levels_.push_back(0);
    links_.emplace_back(1);
}

std::vector<int> HNSW::search(const float*, std::size_t, std::size_t) const {
    return {};  // TODO: search from the entry point
}
