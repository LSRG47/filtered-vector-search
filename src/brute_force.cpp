#include "brute_force.hpp"

#include <queue>
#include <utility>

float l2_squared(const float* a, const float* b, std::size_t dim) {
    // 16 independent running sums, one per lane. Each lane only ever adds to itself, so the compiler can map
    // the inner loop onto SIMD registers (NEON on Apple Silicon, AVX on x86) without reordering any float
    // math. A single running sum can't be vectorized that way: changing the order of float additions changes
    // the result.
    constexpr std::size_t W = 16;
    float acc[W] = {};
    std::size_t i = 0;
    for (; i + W <= dim; i += W) {
        for (std::size_t j = 0; j < W; ++j) {
            float d = a[i + j] - b[i + j];
            acc[j] += d * d;
        }
    }
    float sum = 0.0f;
    for (std::size_t j = 0; j < W; ++j) sum += acc[j];
    for (; i < dim; ++i) {  // leftover when dim isn't a multiple of 16
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

std::vector<int> brute_force_knn(const float* base, std::size_t n, std::size_t dim, const float* query,
                                 std::size_t k) {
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