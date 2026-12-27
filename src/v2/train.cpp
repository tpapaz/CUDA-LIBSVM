#include "search.hpp"
#include <omp.h>
#include <filesystem>
#include <set>

#ifdef CPU_TEST_ONLY
std::unique_ptr<Backend> cpu_backend(Shape, const double*);
#else
#include <cuda_runtime_api.h>
#include <future>
#endif

namespace cuda_libsvm {
namespace fs = std::filesystem;

#ifndef CPU_TEST_ONLY
double detail::read_with_cuda(std::function<void()> read) {
    // Keep the caller's device and context. Only the CPU reader runs off-thread.
    auto reading = std::async(std::launch::async, std::move(read));
    auto start = Clock::now();
    size_t available, total;
    auto status = cudaMemGetInfo(&available, &total);
    double seconds = elapsed(start);
    reading.get(); // Preserve input diagnostics even if CUDA also failed.
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    // The backend checks current capacity again once the shape is known.
    return seconds;
}
#endif

Settings Settings::original_grid() {
    Settings settings;
    settings.costs.clear();
    settings.gammas.clear();
    for (int i = -5; i <= 15; i += 2) settings.costs.push_back(std::ldexp(1., i));
    for (int i = 3; i >= -15; i -= 2) settings.gammas.push_back(std::ldexp(1., i));
    return settings;
}

struct Result::Impl {
    int width;
    std::vector<Score> scores;
    Score best;
    std::vector<int> folds;
    std::vector<Range> ranges;
    std::unique_ptr<MinMax> scaler;
    std::vector<std::vector<svm_node>> support;
    detail::Model model;

    Impl(detail::Search& search, detail::Model fitted)
        : width(search.data.s.d), scores(std::move(search.scores)), best(search.best),
          folds(std::move(search.data.fold)), scaler(std::move(search.range)), model(std::move(fitted)) {
        if (scaler) {
            for (int j = 0; j < width; ++j)
                ranges.push_back({scaler->low[j], scaler->high[j]});
        }
        // LIBSVM borrows its feature storage. Keep only the selected rows.
        support.reserve(model->l);
        for (int i = 0; i < model->l; ++i) {
            support.push_back(std::move(search.data.raw.at(model->sv_indices[i] - 1)));
            model->SV[i] = support.back().data();
        }
    }
};

Result::Result(std::shared_ptr<const Impl> state) : impl(std::move(state)) {}
const std::vector<Score>& Result::scores() const { return impl->scores; }
Score Result::best() const { return impl->best; }
const std::vector<int>& Result::fold_ids() const { return impl->folds; }
const std::vector<Range>& Result::ranges() const { return impl->ranges; }
int Result::features() const { return impl->width; }

int Result::predict(const std::vector<double>& row) const {
    if (row.size() != size_t(features())) throw std::invalid_argument("wrong feature count");
    std::vector<svm_node> nodes;
    for (int j = 0; j < features(); ++j) {
        if (!std::isfinite(row[j])) throw std::invalid_argument("nonfinite prediction input");
        double value = impl->scaler ? impl->scaler->transform(j, row[j]) : row[j];
        if (value != 0.) nodes.push_back({j + 1, value});
    }
    nodes.push_back({-1, 0.});
    return int(svm_predict(impl->model.get(), nodes.data()));
}

static void validate_grid(const std::vector<double>& values) {
    std::set<double> unique;
    if (values.empty()) throw std::invalid_argument("empty grid axis");
    for (double v : values)
        if (!std::isfinite(v) || v <= 0. || !unique.insert(v).second)
            throw std::invalid_argument("grid values must be finite, positive and distinct");
}

Result train(const std::string& dataset, const Settings& settings) {
    validate_grid(settings.costs);
    validate_grid(settings.gammas);
    if (settings.folds < 2) throw std::invalid_argument("at least two folds required");
    if (settings.costs.size() > size_t(INT_MAX) / settings.folds / settings.gammas.size())
        throw std::invalid_argument("too many grid fits");
    const int jobs = int(settings.costs.size()) * (settings.minmax ? 1 : settings.folds);
    const int workers = std::min(jobs, omp_get_max_threads());
    static const bool quiet = [] { svm_set_print_string_function([](const char*) {}); return true; }();
    (void)quiet;
    detail::Search search;
    auto read = [&](bool gpu) {
        search.data.read(dataset, false, gpu, workers, settings.minmax, true, settings.folds, settings.seed);
    };
#ifdef CPU_TEST_ONLY
    read(false);
    auto factory = [](Shape s, const double* x, Times&) { return cpu_backend(s, x); };
#else
    detail::read_with_cuda([&] { read(true); });
    auto factory = cuda_backend;
#endif
    search.run(settings, factory, workers);
    search.prepare(settings, factory);
    auto fitted = search.fit(true);
    return Result(std::make_shared<Result::Impl>(search, std::move(fitted)));
}

void Result::save(const std::string& path) const {
    if (path.empty()) throw std::invalid_argument("empty output path");
    std::vector<std::string> files{path + ".scores.csv", path + ".folds"};
    const std::string range = path + ".range";
    if (impl->scaler) files.push_back(range);
    files.push_back(path);
    for (const auto& file : files)
        if (fs::exists(file)) throw std::runtime_error("output already exists: " + file);
    if (!impl->scaler && fs::exists(range)) throw std::runtime_error("existing scaling range: " + range);
    const fs::path stage = path + ".partial";
    if (!fs::create_directory(stage)) throw std::runtime_error("output in progress: " + path);
    auto staged = [&](const std::string& file) { return stage / fs::path(file).filename(); };
    auto cleanup = [&] {
        std::error_code ec;
        for (const auto& file : files) fs::remove(staged(file), ec);
        fs::remove(stage, ec);
    };
    size_t published = 0;
    try {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(staged(files[0]));
        out << "C,gamma,correct,total,selected\n" << std::setprecision(17);
        for (auto score : scores())
            out << score.c << ',' << score.gamma << ',' << score.correct << ',' << fold_ids().size()
                << ',' << (score.c == best().c && score.gamma == best().gamma) << '\n';
        out.close();
        out.open(staged(files[1]));
        for (size_t i = 0; i < fold_ids().size(); ++i) out << i << ' ' << fold_ids()[i] << '\n';
        out.close();
        if (impl->scaler) impl->scaler->save(staged(range).string());
        if (svm_save_model(staged(path).string().c_str(), impl->model.get()))
            throw std::runtime_error("failed to write RBF model");
        // Publish complete files without replacing a racing writer.
        // The model is the last file published and marks a successful export.
        for (const auto& file : files) {
#ifdef _WIN32
            if (!MoveFileW(staged(file).c_str(), fs::path(file).c_str())) {
                const auto error = GetLastError();
                throw std::system_error(int(error), std::system_category(), "publishing " + file);
            }
#else
            fs::create_hard_link(staged(file), file);
#endif
            ++published;
        }
    } catch (...) {
        std::error_code ec;
        while (published) fs::remove(files[--published], ec);
        cleanup();
        throw;
    }
    cleanup();
}
} // namespace cuda_libsvm
