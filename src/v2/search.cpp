#include "search.hpp"
#include <omp.h>
#include <exception>
#include <numeric>
#include <tuple>

namespace cuda_libsvm::detail {

static Model solve(std::vector<svm_node*>& train, std::vector<double>& labels,
                   Score candidate, bool precomputed, Solver solver = {}) {
    svm_problem problem{int(labels.size()), labels.data(), train.data()};
    svm_parameter p{};
    p.svm_type = C_SVC;
    p.kernel_type = precomputed ? PRECOMPUTED : RBF;
    p.C = candidate.c;
    p.gamma = candidate.gamma;
    p.eps = .001;
    p.cache_size = cache_mb;
    p.shrinking = 1;
    if (auto* error = svm_check_parameter(&problem, &p)) throw std::runtime_error(error);
    return Model(solver.train(&problem, &p), Deleter{solver.destroy});
}

static int validate(const Data& data, const KernelMatrix* kernel, Score candidate,
                    int fold, int* predictions) {
    std::vector<svm_node*> train, valid;
    std::vector<double> labels;
    std::vector<size_t> indices;
    size_t k = 0;
    for (size_t i = 0; i < data.labels.size(); ++i) {
        if (data.fold[i] < 0) continue;
        auto* row = kernel ? kernel->rows[k++] : data.rows[i];
        if (data.fold[i] == fold) {
            valid.push_back(row);
            indices.push_back(i);
        } else {
            train.push_back(row);
            labels.push_back(data.labels[i]);
        }
    }
    auto model = solve(train, labels, candidate, kernel != nullptr);
    int correct = 0;
    for (size_t j = 0; j < valid.size(); ++j) {
        double prediction = svm_predict(model.get(), valid[j]);
        const auto i = indices[j];
        if (predictions) predictions[i] = int(prediction);
        correct += prediction == data.labels[i];
    }
    return correct;
}

void Search::run(const Settings& settings, Factory factory, int workers, bool reuse, bool verify) {
    const auto& costs = settings.costs;
    const auto& gammas = settings.gammas;
    const bool scale = settings.minmax;
    const int active = scale ? 1 : settings.folds;
    // Direct RBF fits share no kernel and can span gamma values in parallel.
    const int batch = !factory ? int(costs.size() * gammas.size()) : (reuse ? int(costs.size()) : 1);
    const int jobs = batch * active;
    const auto stride = data.labels.size();
    if (factory) kernel = std::make_unique<KernelMatrix>(data.s);
    for (double gamma : gammas)
        for (double c : costs) scores.push_back({c, gamma, 0});
    if (verify) predictions.resize(stride * scores.size());
    std::vector<double> scaled(scale ? data.s.features() : 0);
    std::vector<int> correct(jobs);
    std::vector<std::exception_ptr> errors(jobs);
    for (int pass = 0; pass < (scale ? settings.folds : 1); ++pass) {
        const double* x = data.x.data();
        if (scale) {
            MinMax(data, pass).apply(x, scaled.data(), data.s.n);
            x = scaled.data();
        }
        std::unique_ptr<Backend> backend;
        if (factory) backend = factory(data.s, x, timing);
        else feature_rows(data, x);
        for (size_t first = 0; first < scores.size(); first += batch) {
            if (backend) {
                if (!reuse || first == 0) {
                    backend->distances(timing);
                    ++timing.distances;
                }
                kernel->generate(*backend, scores[first].gamma, timing);
            }
            auto start = Clock::now();
            // The kernel is read-only until every private fit has finished.
            #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(dynamic, 1)
            for (int j = 0; j < jobs; ++j) {
                if (j == 0) team_size = omp_get_num_threads();
                const size_t k = first + j / active;
                int* out = verify ? predictions.data() + k * stride : nullptr;
                try {
                    correct[j] = validate(data, kernel.get(), scores[k], scale ? pass : j % active, out);
                } catch (...) {
                    errors[j] = std::current_exception();
                }
            }
            for (const auto& error : errors)
                if (error) std::rethrow_exception(error);
            timing.fits += jobs;
            timing.solver += elapsed(start);
            for (int i = 0; i < batch; ++i) {
                auto from = correct.begin() + i * active;
                scores[first + i].correct += std::accumulate(from, from + active, 0);
            }
        }
        if (!scale) retained = std::move(backend);
    }
    best = *std::min_element(scores.begin(), scores.end(), [](const Score& a, const Score& b) {
        if (a.correct != b.correct) return a.correct > b.correct;
        return std::tie(a.c, a.gamma) < std::tie(b.c, b.gamma);
    });
}

double Search::prepare(const Settings& settings, Factory factory) {
    if (!factory) kernel.reset();
    if (settings.minmax) {
        range = std::make_unique<MinMax>(data, -1);
        range->apply(data.x.data(), data.x.data(), data.s.n);
    }
    const auto start = Clock::now();
    if (factory) {
        if (range) {
            // The full training split has its own ranges and distances.
            retained = factory(data.s, data.x.data(), extra);
            retained->distances(extra);
            ++extra.distances;
        }
        if (range || best.gamma != settings.gammas.back())
            kernel->generate(*retained, best.gamma, extra);
    }
    retained.reset();
    const double seconds = factory ? elapsed(start) : 0.;
    feature_rows(data, data.x.data(), range.get());
    return seconds;
}

Model Search::fit(bool precomputed, Solver solver) {
    std::vector<svm_node*> features;
    std::vector<double> labels;
    for (size_t i = 0; i < data.labels.size(); ++i) {
        if (data.fold[i] < 0) continue;
        features.push_back(data.rows[i]);
        labels.push_back(data.labels[i]);
    }
    auto model = solve(precomputed ? kernel->rows : features, labels, best, precomputed, solver);
    if (precomputed) {
        // Indices refer to the training problem, before grouping by class.
        for (int i = 0; i < model->l; ++i)
            model->SV[i] = features.at(model->sv_indices[i] - 1);
        model->param.kernel_type = RBF;
    }
    return model;
}
} // namespace cuda_libsvm::detail
