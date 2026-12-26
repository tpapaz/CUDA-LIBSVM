#include "data.hpp"

#include <iomanip>
#include <iostream>
#include <tuple>

namespace {
std::unique_ptr<Backend> make_backend(bool gpu, Shape s, const double* x, Times& t) {
    if (gpu) {
#ifdef ENABLE_CUDA
        return cuda_backend(s, x, t);
#else
        throw std::runtime_error("CUDA was disabled at build time");
#endif
    }
    auto start = Clock::now();
    auto result = cpu_backend(s, x);
    t.init += elapsed(start);
    return result;
}

void check_matrix(bool gpu) {
    // Includes exact duplicates, a near duplicate and a partial final slab.
    Shape s{131, 3};
    std::vector<double> x(s.features());
    for (size_t i = 0; i < x.size(); ++i) x[i] = double(i % 13) / 7.;
    x[13 * s.d] += 1e-6;
    Times t;
    KernelMatrix kernel(s);
    auto backend = make_backend(gpu, s, x.data(), t);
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

struct Candidate {
    double c, gamma;
    int correct = -1;
};

// One common training path for raw RBF and both precomputed backends.
// For the reference holdout pass, validation_fold == -1.
int evaluate(const Data& data, const std::vector<svm_node*>& rows, bool reference,
             Candidate candidate, int validation_fold) {
    std::vector<svm_node*> train, valid;
    std::vector<double> y;
    std::vector<size_t> indices;
    size_t kernel_row = 0;
    for (size_t i = 0; i < data.labels.size(); ++i) {
        if (data.fold[i] < 0 && validation_fold != -1) continue;
        auto* row = rows[reference ? i : kernel_row++];
        if (data.fold[i] == validation_fold) {
            valid.push_back(row);
            indices.push_back(i);
        } else {
            train.push_back(row);
            y.push_back(data.labels[i]);
        }
    }
    svm_problem problem{int(y.size()), y.data(), train.data()};
    svm_parameter p{};
    p.svm_type = C_SVC;
    p.kernel_type = reference ? RBF : PRECOMPUTED;
    p.C = candidate.c;
    p.gamma = candidate.gamma;
    p.eps = .001;
    p.cache_size = cache_mb;
    p.shrinking = 1;
    if (auto* error = svm_check_parameter(&problem, &p)) throw std::runtime_error(error);
    auto* model = svm_train(&problem, &p);
    int correct = 0;
    for (size_t j = 0; j < valid.size(); ++j) {
        double prediction = svm_predict(model, valid[j]);
        const auto i = indices[j];
        correct += prediction == data.labels[i];
        if (validation_fold == -1)
            std::cout << "held," << data.source[i] << ',' << data.labels[i] << ',' << prediction << '\n';
    }
    svm_free_and_destroy_model(&model);
    return correct;
}

void search(const std::string& base, const std::string& mode) {
    const bool reference = mode == "reference", gpu = mode == "cuda";
    const bool reuse = mode != "cpu-repeat";
    auto start = Clock::now();
    Data data;
    data.read(base, reference, gpu);
    double load = elapsed(start);
    auto begin = Clock::now();
    Times t;
    std::unique_ptr<KernelMatrix> kernel;
    std::unique_ptr<Backend> backend;
    if (!reference) {
        backend = make_backend(gpu, data.s, data.x.data(), t);
        kernel = std::make_unique<KernelMatrix>(data.s);
    }
    Candidate best{};
    std::cout << std::setprecision(12);
    for (int exponent : {-15, -13, -11}) {
        double gamma = std::ldexp(1., exponent);
        bool kernel_ready = false;
        for (double c : {0.5, 2., 8.}) {
            if (!reference && !kernel_ready) {
                if (!reuse || !t.distances) {
                    backend->distances(t);
                    ++t.distances;
                }
                kernel->generate(*backend, gamma, t);
                kernel_ready = reuse;
            }
            auto solve = Clock::now();
            Candidate current{c, gamma, 0};
            for (int f = 0; f < folds; ++f) {
                current.correct += evaluate(data, reference ? data.rows : kernel->rows, reference, current, f);
                ++t.fits;
            }
            t.solver += elapsed(solve);
            std::cout << "candidate," << c << ',' << gamma << ',' << current.correct << '\n';
            if (current.correct > best.correct ||
                (current.correct == best.correct && std::tie(c, gamma) < std::tie(best.c, best.gamma)))
                best = current;
        }
    }
    const double seconds = elapsed(begin);
    std::cout << "best," << best.c << ',' << best.gamma << ',' << best.correct << '\n'
              << "counts," << t.distances << ',' << t.kernels << ',' << t.fits << '\n'
              << "timing," << mode << ',' << data.s.n << ',' << data.s.d << ',' << load << ','
              << t.init << ',' << t.upload << ',' << t.distance << ',' << t.rbf << ',' << t.download
              << ',' << t.pack << ',' << t.solver << ',' << seconds << '\n';
    if (reference && data.labels.size() > size_t(data.s.n))
        evaluate(data, data.rows, true, best, -1);
}
} // namespace

int main(int argc, char** argv) try {
    svm_set_print_string_function([](const char*) {});
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc != 3 || (mode != "cpu" && mode != "cpu-repeat" && mode != "reference" && mode != "cuda"))
        throw std::runtime_error("usage: pilot reference|cpu|cpu-repeat|cuda DATA_PREFIX|--check");
    if (std::string(argv[2]) == "--check") check_matrix(mode == "cuda");
    else search(argv[2], mode);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "pilot: " << e.what() << '\n';
    return 1;
}
