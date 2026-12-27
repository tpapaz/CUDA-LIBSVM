#include "cuda_libsvm.hpp"
#include <charconv>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
constexpr auto usage =
#ifdef CUDA_LIBSVM_VERSION
    "cuda-libsvm --version\n"
#endif
    "cuda-libsvm train INPUT --output MODEL [--folds 5] [--seed 42] [--scale minmax]\n"
    "                   [--c 0.5,2,8 --gamma 0.000030517578125,0.0001220703125,0.00048828125]\n"
    "                   [--preset original]\n"
    "Default: prepared features and a 3 x 3 grid. The original 11 x 10 preset replaces both lists.\n";

template<class T>
T integer(const std::string& value) {
    T number{};
    const auto end = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("invalid integer: " + value);
    return number;
}

std::vector<double> axis(const std::string& text) {
    std::vector<double> result;
    size_t start = 0;
    for (;;) {
        const auto end = text.find(',', start);
        auto value = text.substr(start, end - start);
        char* rest;
        double v = std::strtod(value.c_str(), &rest);
        if (value.empty() || *rest) throw std::invalid_argument("invalid grid list: " + text);
        result.push_back(v);
        if (end == std::string::npos) return result;
        start = end + 1;
    }
}
} // namespace

int main(int argc, char** argv) try {
#ifdef CUDA_LIBSVM_VERSION
    if (argc == 2 && std::string(argv[1]) == "--version") {
        std::cout << "CUDA-LIBSVM " CUDA_LIBSVM_VERSION " (nvcc " CUDA_LIBSVM_NVCC ", LIBSVM 3.37)\n";
        return 0;
    }
#endif
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    if (argc < 3 || std::string(argv[1]) != "train") throw std::invalid_argument("expected train INPUT");
    cuda_libsvm::Settings settings;
    std::string output;
    std::set<std::string> flags;
    for (int i = 3; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 == argc || !flags.insert(key).second)
            throw std::invalid_argument("missing value or repeated option: " + key);
        const std::string value = argv[i + 1];
        if (key == "--output") output = value;
        else if (key == "--folds") settings.folds = integer<int>(value);
        else if (key == "--seed") settings.seed = integer<std::uint32_t>(value);
        else if (key == "--c") settings.costs = axis(value);
        else if (key == "--gamma") settings.gammas = axis(value);
        else if (key == "--scale" && value == "minmax") settings.minmax = true;
        else if (key == "--preset" && value == "original") {
            auto grid = cuda_libsvm::Settings::original_grid();
            settings.costs = grid.costs;
            settings.gammas = grid.gammas;
        } else throw std::invalid_argument("invalid option or value: " + key + " " + value);
    }
    if (output.empty()) throw std::invalid_argument("--output is required");
    if (flags.count("--preset") && (flags.count("--c") || flags.count("--gamma")))
        throw std::invalid_argument("choose --preset or explicit lists");
    auto result = cuda_libsvm::train(argv[2], settings);
    result.save(output);
    auto best = result.best();
    std::cout << std::setprecision(17) << "C=" << best.c << " gamma=" << best.gamma
              << " correct=" << best.correct << '/' << result.fold_ids().size()
              << " folds=" << settings.folds << " seed=" << settings.seed
              << " model=" << output << '\n';
    return 0;
} catch (const std::invalid_argument& error) {
    std::cerr << "cuda-libsvm: " << error.what() << '\n' << usage;
    return 2;
} catch (const std::exception& error) {
    std::cerr << "cuda-libsvm: " << error.what() << '\n';
    return 1;
}
