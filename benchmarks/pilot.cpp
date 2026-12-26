#include "search.hpp"

#include <cblas.h>
#include <omp.h>
#ifdef ENABLE_CUDA
#include <cuda_runtime_api.h>
#include <future>
#endif
#include <filesystem>
#include <optional>
#include <iomanip>
#include <iostream>

extern "C" svm_model* train_omp(const svm_problem*, const svm_parameter*);
extern "C" void destroy_omp(svm_model**);

std::unique_ptr<Backend> cpu_backend(Shape, const double*);

namespace {
using namespace cuda_libsvm;
using namespace cuda_libsvm::detail;
namespace fs = std::filesystem;
Factory make_backend(bool gpu) {
    if (gpu) {
#ifdef ENABLE_CUDA
        return cuda_backend;
#else
        throw std::runtime_error("CUDA was disabled at build time");
#endif
    }
    return [](Shape s, const double* x, Times& t) {
        auto start = Clock::now();
        auto result = cpu_backend(s, x);
        t.init += elapsed(start);
        return result;
    };
}

void check_matrix(bool gpu) {
    // Includes exact duplicates, a near duplicate and a partial final slab.
    Shape s{131, 3};
    std::vector<double> x(s.features());
    for (size_t i = 0; i < x.size(); ++i) x[i] = double(i % 13) / 7.;
    x[13 * s.d] += 1e-6;
    Times t;
    KernelMatrix kernel(s);
    auto backend = make_backend(gpu)(s, x.data(), t);
    backend->distances(t);
    for (double gamma : {0.125, 2.}) {
        kernel.generate(*backend, gamma, t);
        for (int i = 0; i < s.n; ++i) {
            for (int j = 0; j < s.n; ++j) {
                double d2 = 0.;
                for (int k = 0; k < s.d; ++k) {
                    double diff = x[i*s.d+k] - x[j*s.d+k];
                    d2 += diff * diff;
                }
                double v = kernel.rows[i][j+1].value;
                if ((i == j && v != 1.) || std::abs(v - kernel.rows[j][i+1].value) > 1e-12
                    || std::abs(v - std::exp(-gamma*d2)) > 1e-12)
                    throw std::runtime_error("direct kernel check failed");
            }
        }
    }
}

enum class Refit { Serial, OpenMP, Kernel };

void search(const std::string& base, const std::string& mode, bool parallel, bool verify,
            bool scale, const fs::path& output, Refit refit, bool overlap) {
    Settings settings;
    settings.minmax = scale;
    const int tasks = int(settings.costs.size()) * (scale ? 1 : settings.folds)
                    * (mode == "reference" ? int(settings.gammas.size()) : 1);
    const int workers = parallel ? std::min(tasks, omp_get_max_threads()) : 1;
    const bool reference = mode == "reference", gpu = mode == "cuda";
    const auto factory = reference ? nullptr : make_backend(gpu);
    auto start = Clock::now();
    Search run;
    auto& data = run.data;
    auto read = [&] {
        data.read(base + ".svm", reference, gpu, workers, scale, !output.empty(),
                  settings.folds, settings.seed, base + ".folds");
    };
    double first_call = 0.;
    if (overlap) {
#ifdef ENABLE_CUDA
        // Keep CUDA on the calling thread. The backend still checks capacity
        // immediately before allocation, after the reader knows the shape.
        auto reading = std::async(std::launch::async, read);
        auto begin = Clock::now();
        size_t available, total;
        auto status = cudaMemGetInfo(&available, &total);
        first_call = elapsed(begin);
        reading.get();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#else
        throw std::runtime_error("CUDA was disabled at build time");
#endif
    } else read();
    double load = elapsed(start);
    auto begin = Clock::now();
    run.run(settings, factory, workers, mode != "cpu-repeat", verify);
    if (refit != Refit::Kernel) run.retained.reset();
    const auto& t = run.timing;
    const auto& best = run.best;
    std::cout << std::setprecision(12);
    if (overlap) std::cout << "overlap," << first_call << '\n';
    for (auto current : run.scores)
        std::cout << "candidate," << current.c << ',' << current.gamma << ',' << current.correct << '\n';
    const double seconds = elapsed(begin);
    std::cout << "best," << best.c << ',' << best.gamma << ',' << best.correct << '\n'
              << "counts," << t.distances << ',' << t.kernels << ',' << t.fits << '\n'
              << "timing," << mode << ',' << data.s.n << ',' << data.s.d << ',' << load << ','
              << t.init << ',' << t.upload << ',' << t.distance << ',' << t.rbf << ',' << t.download
              << ',' << t.pack << ',' << t.solver << ',' << seconds << '\n';
    if (!output.empty() || (reference && data.labels.size() > size_t(data.s.n))) {
        std::cout.flush();
        const bool precomputed = refit == Refit::Kernel;
        const auto seconds = run.prepare(settings, precomputed ? factory : nullptr);
        std::cout << "final_kernel," << run.extra.distances << ',' << run.extra.kernels << ','
                  << seconds << '\n';
        const auto fit = Clock::now();
        auto model = run.fit(precomputed, refit == Refit::OpenMP ? Solver{train_omp, destroy_omp} : Solver{});
        if (!output.empty()) {
            const auto write = Clock::now();
            if (!fs::create_directory(output)) throw std::runtime_error("output directory already exists");
            if (run.range) run.range->save((output / "classifier.range").string());
            if (svm_save_model((output / "classifier.model").string().c_str(), model.get()))
                throw std::runtime_error("failed to write RBF model");
            const auto saved = Clock::now();
            std::cout << "refit," << data.s.n << ','
                      << std::chrono::duration<double>(write - fit).count() << ','
                      << std::chrono::duration<double>(saved - write).count() << ','
                      << std::chrono::duration<double>(saved - start).count() << '\n' << std::flush;
        }
        for (size_t i = 0; i < data.labels.size(); ++i)
            if (data.fold[i] < 0)
                std::cout << "held," << data.source[i] << ',' << data.labels[i] << ','
                          << svm_predict(model.get(), data.rows[i]) << '\n';
    }
    if (verify) {
        const auto& predictions = run.predictions;
        auto stride = data.labels.size();
        std::cout << "predictions," << run.team_size;
        for (size_t i = 0; i < predictions.size(); ++i)
            if (data.fold[i % stride] >= 0) std::cout << ',' << predictions[i];
        std::cout << '\n';
    }
}
} // namespace

int main(int argc, char** argv) try {
    svm_set_print_string_function([](const char*) {});
    const std::string mode = argc > 1 ? argv[1] : "";
    bool twice = false, parallel = false, verify = false, scale = false, overlap = false;
    fs::path output;
    std::optional<Refit> requested_refit;
    for (int i = 3; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--twice") twice = true;
        else if (flag == "--parallel") parallel = true;
        else if (flag == "--verify") verify = true;
        else if (flag == "--minmax") scale = true;
        else if (flag == "--overlap-init" && mode == "cuda") overlap = true;
        else if (flag == "--refit" && i + 1 < argc && !requested_refit) {
            const std::string value = argv[++i];
            if (value == "serial") requested_refit = Refit::Serial;
            else if (value == "omp") requested_refit = Refit::OpenMP;
            else if (value == "kernel") requested_refit = Refit::Kernel;
            else throw std::runtime_error("expected --refit serial|omp|kernel");
        }
        else if (flag == "--export" && i + 1 < argc && output.empty()) {
            output = argv[++i];
            if (output.empty() || fs::exists(output)) throw std::runtime_error("expected a new output directory");
        } else throw std::runtime_error("invalid flag " + flag);
    }
    if (argc < 3 || (mode != "cpu" && mode != "cpu-repeat" && mode != "reference" && mode != "cuda")
        || (argc > 3 && std::string(argv[2]) == "--check")
        || (twice && mode != "cpu" && mode != "cuda"))
        throw std::runtime_error("usage: pilot reference|cpu|cpu-repeat|cuda DATA_PREFIX|--check [--twice] [--parallel] [--verify] [--minmax] [--overlap-init] [--export NEW_DIR] [--refit serial|omp|kernel]");
    if (requested_refit && (output.empty() || mode == "reference"))
        throw std::runtime_error("--refit requires cpu or cuda with --export");
    const auto refit = requested_refit.value_or(
        output.empty() || mode == "reference" ? Refit::Serial : Refit::Kernel);
    const bool paired_export = twice && !output.empty();
    if (paired_export && !fs::create_directory(output))
        throw std::runtime_error("output directory already exists");
    if (std::string(argv[2]) == "--check") check_matrix(mode == "cuda");
    else search(argv[2], mode, parallel, verify, scale, paired_export ? output / "cold" : output, refit, overlap);
    if (twice) {
        // Keep process/runtime state only. Recreate the handle, buffers, upload,
        // distances and solver to avoid crediting cached results to CUDA.
        search(argv[2], mode, parallel, verify, scale, paired_export ? output / "warm" : output, refit, overlap);
        std::cout << "threads," << openblas_get_num_threads() << ',' << omp_get_max_threads() << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "pilot: " << e.what() << '\n';
    return 1;
}
