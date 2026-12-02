#pragma once
#include <cstddef>
#include <vector>

// Squared Euclidean distance between two vectors of length dim.
float l2_squared(const float* a, const float* b, std::size_t dim);

// Exact k nearest neighbors of `query` among the n vectors in `base` (row-major, n x dim).
// Returns the ids of the k closest vectors, closest first.
std::vector<int> brute_force_knn(const float* base, std::size_t n, std::size_t dim,
                                 const float* query, std::size_t k);
