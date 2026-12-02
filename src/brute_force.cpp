#include "brute_force.hpp"

#include <queue>
#include <utility>

float l2_squared(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

std::vector<int> brute_force_knn(const float* base, std::size_t n, std::size_t dim,
                                 const float* query, std::size_t k) {
    // Max-heap of (distance, id): the worst of the current best k is always on top.
    std::priority_queue<std::pair<float, int>> heap;
    for (std::size_t i = 0; i < n; ++i) {
        float d = l2_squared(base + i * dim, query, dim);
        if (heap.size() < k) {
            heap.push({d, static_cast<int>(i)});
        } else if (d < heap.top().first) {
            heap.pop();
            heap.push({d, static_cast<int>(i)});
        }
    }
    // Popping gives farthest first, so fill the result from the back.
    std::vector<int> result(heap.size());
    for (int j = static_cast<int>(heap.size()) - 1; j >= 0; --j) {
        result[j] = heap.top().second;
        heap.pop();
    }
    return result;
}