// Correctness tests for the exact search baseline. Run with: ctest --test-dir build --output-on-failure
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "brute_force.hpp"

static int failures = 0;
#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAILED %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++failures;                                                    \
        }                                                                  \
    } while (0)

static void test_l2_squared() {
    float a[3] = {1, 2, 3}, b[3] = {4, 6, 3};
    CHECK(l2_squared(a, b, 3) == 25.0f);  // 3^2 + 4^2 + 0^2
    CHECK(l2_squared(a, a, 3) == 0.0f);
}

static void test_matches_full_sort() {
    const std::size_t n = 500, dim = 16, k = 10;
    std::mt19937 rng(7);
    std::normal_distribution<float> gauss;
    std::vector<float> base(n * dim), query(dim);
    for (float& x : base) x = gauss(rng);
    for (float& x : query) x = gauss(rng);

    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        return l2_squared(base.data() + i * dim, query.data(), dim) <
               l2_squared(base.data() + j * dim, query.data(), dim);
    });
    auto found = brute_force_knn(base.data(), n, dim, query.data(), k);
    CHECK(found.size() == k);
    CHECK(std::equal(found.begin(), found.end(), order.begin()));  // same ids, closest first
}

static void test_k_larger_than_n() {
    float base[2 * 2] = {0, 0, 5, 5}, query[2] = {1, 1};
    auto found = brute_force_knn(base, 2, 2, query, 10);
    CHECK(found.size() == 2);
    CHECK(found[0] == 0 && found[1] == 1);
}

int main() {
    test_l2_squared();
    test_matches_full_sort();
    test_k_larger_than_n();
    if (failures == 0) std::printf("all brute force tests passed\n");
    return failures == 0 ? 0 : 1;
}
