#include "kernel.hpp"

#include <cblas.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

void check_capacity(const char* type, size_t required, size_t available) {
    if (required > available)
        throw std::runtime_error(std::string(type) + " required " + std::to_string(required)
            + " bytes, available " + std::to_string(available) + " bytes");
}

class Cpu final : public Backend {
    Shape s;
    const double* x;
    std::vector<double> dist, norm;
public:
    Cpu(Shape shape, const double* features)
        : s(shape), x(features), dist(s.square()), norm(s.n) {}

    void distances(Times& times) override {
        auto start = Clock::now();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, s.n, s.n, s.d,
                    1., x, s.d, x, s.d, 0., dist.data(), s.n);
        for (int i = 0; i < s.n; ++i)
            norm[i] = dist[size_t(i) * s.n + i];
        #pragma omp parallel for
        for (int i = 0; i < s.n; ++i) {
            for (int j = 0; j < s.n; ++j) {
                auto& v = dist[size_t(i) * s.n + j];
                v = i == j ? 0. : std::max(norm[i] + norm[j] - 2. * v, 0.);
            }
        }
        times.distance += elapsed(start);
    }

    void rows(int first, int count, double gamma, double* output, Times& times) override {
        auto start = Clock::now();
        const auto* src = dist.data() + size_t(first) * s.n;
        #pragma omp parallel for
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < s.n; ++j) {
                const size_t k = size_t(i) * s.n + j;
                output[k] = std::exp(-gamma * src[k]);
            }
        }
        times.rbf += elapsed(start);
    }
};

std::unique_ptr<Backend> cpu_backend(Shape s, const double* x) {
    return std::make_unique<Cpu>(s, x);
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
