// Readers for the TEXMEX .fvecs / .ivecs formats used by SIFT and other ANN benchmarks.
// Each vector is stored as: int32 dim, then dim values (float for .fvecs, int32 for .ivecs).
#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
struct Matrix {
    std::size_t rows = 0;
    std::size_t dim = 0;
    std::vector<T> data;  // row-major: row i starts at data[i * dim]

    const T* row(std::size_t i) const { return data.data() + i * dim; }
};

template <typename T>
Matrix<T> load_vecs(const std::string& path, std::size_t max_rows = SIZE_MAX) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    Matrix<T> m;
    int32_t dim = 0;
    while (m.rows < max_rows && in.read(reinterpret_cast<char*>(&dim), sizeof(dim))) {
        if (m.dim == 0) m.dim = static_cast<std::size_t>(dim);
        if (static_cast<std::size_t>(dim) != m.dim) throw std::runtime_error("inconsistent dim in " + path);
        std::size_t old = m.data.size();
        m.data.resize(old + m.dim);
        if (!in.read(reinterpret_cast<char*>(m.data.data() + old), m.dim * sizeof(T)))
            throw std::runtime_error("truncated file " + path);
        ++m.rows;
    }
    return m;
}
