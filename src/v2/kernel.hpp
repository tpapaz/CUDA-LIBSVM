#pragma once

#include <svm.h>
#include <chrono>
#include <cstddef>
#include <memory>
#include <vector>

using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Shape {
    int n, d;
    size_t square() const { return size_t(n) * n; }
    size_t features() const { return size_t(n) * d; }
    int batch() const { return n < 128 ? n : 128; }
    size_t slab() const { return size_t(batch()) * n; }
};

// Subtracting nearly equal dot products can lose even a nonzero distance.
// If the gap is within sqrt(double epsilon) of the norm sum, compute it
// directly. This also handles negative results and overflow in the Gram matrix.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double squared_distance(const double* x, const double* norm, int d,
                               int i, int j, double dot) {
    if (i == j) return 0.;
    const double scale = norm[i] + norm[j];
    const double distance = scale - 2. * dot;
    if (distance > 0x1p-26 * scale) return distance;

    const double* a = x + size_t(i) * d;
    const double* b = x + size_t(j) * d;
    double sum = 0.;
    for (int k = 0; k < d; ++k) {
        const double diff = a[k] - b[k];
        sum += diff * diff;
    }
    return sum;
}

struct Times {
    double init = 0, upload = 0, distance = 0, rbf = 0, download = 0, pack = 0, solver = 0;
    int distances = 0, kernels = 0, fits = 0;
};

void check_capacity(const char* type, size_t required, size_t available);

class Backend {
public:
    virtual ~Backend() = default;
    virtual void distances(Times& times) = 0;
    virtual void rows(int first, int count, double gamma, double* output, Times& times) = 0;
};

std::unique_ptr<Backend> cuda_backend(Shape s, const double* x, Times& times);

// Row IDs stay fixed even when LIBSVM reorders a fold's array of pointers.
class KernelMatrix {
    Shape s;
    std::vector<double> slab;
    std::vector<svm_node> nodes;
public:
    std::vector<svm_node*> rows;
    explicit KernelMatrix(Shape size);
    void generate(Backend& backend, double gamma, Times& times);
};
