#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cuda_libsvm {

struct Settings {
    int folds = 5;
    std::uint32_t seed = 42;
    bool minmax = false;
    std::vector<double> costs{0.5, 2, 8};
    std::vector<double> gammas{0x1p-15, 0x1p-13, 0x1p-11};
    static Settings original_grid();
};

struct Score {
    double c, gamma;
    int correct;
};

struct Range {
    double minimum, maximum;
};

// Owns the final RBF model. Copies share its immutable support vectors.
class Result {
    struct Impl;
    std::shared_ptr<const Impl> impl;
    explicit Result(std::shared_ptr<const Impl> state);
    friend Result train(const std::string&, const Settings&);
public:
    const std::vector<Score>& scores() const;
    Score best() const;
    const std::vector<int>& fold_ids() const;
    const std::vector<Range>& ranges() const; // empty for prepared inputs
    int features() const;
    int predict(const std::vector<double>& row) const;
    // Write the model and accompanying files without replacing existing files.
    void save(const std::string& model_path) const;
};

// Read LIBSVM text. Throws on invalid settings, input, capacity or CUDA failure.
Result train(const std::string& dataset, const Settings& settings = {});

} // namespace cuda_libsvm
