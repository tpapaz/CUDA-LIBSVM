#include "kernel.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS error " + std::to_string(int(status)));
}

struct Handle {
    cublasHandle_t value;
    Handle() { check(cublasCreate(&value)); }
    ~Handle() { cublasDestroy(value); }
};

struct Buffer {
    double* data = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&data, count * sizeof(double))); }
    ~Buffer() { cudaFree(data); }
};

__global__ void diagonal(const double* gram, double* norm, int n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) norm[i] = gram[i * n + i];
}

__global__ void squared(double* gram, const double* norm, int n) {
    size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size_t(n) * n) return;
    int i = k / n, j = k % n;
    double v = norm[i] + norm[j] - 2. * gram[k];
    gram[k] = i == j || v < 0. ? 0. : v;
}

__global__ void rbf(const double* dist, double* output, size_t count, double gamma) {
    size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < count) output[k] = exp(-gamma * dist[k]);
}

unsigned blocks(size_t count) {
    return unsigned((count + 255) / 256);
}

class Gpu final : public Backend {
    Shape s;
    Handle handle;
    Buffer x, dist, norm, slab;
public:
    explicit Gpu(Shape shape)
        : s(shape), x(s.features()), dist(s.square()), norm(s.n), slab(s.slab()) {}

    void upload(const double* input) {
        check(cudaMemcpy(x.data, input, s.features() * sizeof(double), cudaMemcpyHostToDevice));
    }

    void distances(Times& times) override {
        auto start = Clock::now();
        // Row-major X is column-major X^T. The Gram matrix is symmetric.
        const double alpha = 1., beta = 0.;
        check(cublasDgemm(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, s.n, s.n, s.d,
                          &alpha, x.data, s.d, x.data, s.d, &beta, dist.data, s.n));
        diagonal<<<blocks(s.n), 256>>>(dist.data, norm.data, s.n);
        check(cudaGetLastError());
        squared<<<blocks(s.square()), 256>>>(dist.data, norm.data, s.n);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        times.distance += elapsed(start);
    }

    void rows(int first, int count, double gamma, double* output, Times& times) override {
        auto start = Clock::now();
        const size_t elements = size_t(count) * s.n;
        rbf<<<blocks(elements), 256>>>(dist.data + size_t(first) * s.n, slab.data, elements, gamma);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        times.rbf += elapsed(start);
        start = Clock::now();
        check(cudaMemcpy(output, slab.data, elements * sizeof(double), cudaMemcpyDeviceToHost));
        times.download += elapsed(start);
    }
};
} // namespace

std::unique_ptr<Backend> cuda_backend(Shape s, const double* x, Times& times) {
    auto start = Clock::now();
    size_t available, total;
    check(cudaMemGetInfo(&available, &total));
    // Input, full distances, diagonal, one transfer slab and cuBLAS headroom.
    check_capacity("VRAM", (s.features() + s.square() + s.n + s.slab()) * sizeof(double)
                   + (64ull << 20), available);
    auto backend = std::make_unique<Gpu>(s);
    times.init += elapsed(start);
    start = Clock::now();
    backend->upload(x);
    times.upload += elapsed(start);
    return backend;
}
