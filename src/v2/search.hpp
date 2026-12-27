#pragma once

#include "cuda_libsvm.hpp"
#include "scaling.hpp"
#include <functional>

namespace cuda_libsvm::detail {

// Returns the first CUDA call's duration, already included in the input stage.
double read_with_cuda(std::function<void()> read);

using Factory = std::unique_ptr<Backend> (*)(Shape, const double*, Times&);
struct Solver {
    decltype(&svm_train) train = svm_train;
    decltype(&svm_free_and_destroy_model) destroy = svm_free_and_destroy_model;
};
struct Deleter {
    decltype(&svm_free_and_destroy_model) destroy;
    void operator()(svm_model* model) const { destroy(&model); }
};
using Model = std::unique_ptr<svm_model, Deleter>;

struct Search {
    Data data;
    Times timing, extra;
    int team_size = 1;
    std::vector<int> predictions;
    std::vector<Score> scores;
    Score best{};
    std::unique_ptr<MinMax> range;
    std::unique_ptr<KernelMatrix> kernel;
    std::unique_ptr<Backend> retained;

    void run(const Settings& settings, Factory factory, int workers,
             bool reuse = true, bool verify = false);
    double prepare(const Settings& settings, Factory factory);
    Model fit(bool precomputed, Solver solver = {});
};

} // namespace cuda_libsvm::detail
