#include "kernel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

void check_capacity(const char* type, size_t required, size_t available) {
    if (required > available)
        throw std::runtime_error(std::string(type) + " required " + std::to_string(required)
            + " bytes, available " + std::to_string(available) + " bytes");
}

KernelMatrix::KernelMatrix(Shape size)
    : s(size), slab(s.slab()), nodes(s.square() + 2ull * s.n), rows(s.n) {
    for (int i = 0; i < s.n; ++i) {
        rows[i] = nodes.data() + size_t(i) * (s.n + 2);
        rows[i][0] = {0, double(i + 1)};
        rows[i][s.n + 1] = {-1, 0.};
    }
}

void KernelMatrix::generate(Backend& backend, double gamma, Times& times) {
    ++times.kernels;
    for (int first = 0; first < s.n; first += s.batch()) {
        const int count = std::min(s.batch(), s.n - first);
        backend.rows(first, count, gamma, slab.data(), times);
        auto start = Clock::now();
        int invalid = 0;
        #pragma omp parallel for reduction(|:invalid)
        for (int i = 0; i < count; ++i) {
            auto* row = rows[first + i];
            for (int j = 0; j < s.n; ++j) {
                double v = slab[size_t(i) * s.n + j];
                invalid |= !(v >= 0. && v <= 1.);
                row[j + 1] = {j + 1, v};
            }
        }
        if (invalid) throw std::runtime_error("invalid kernel value");
        times.pack += elapsed(start);
    }
}
