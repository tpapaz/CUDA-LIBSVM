#include <cuda_libsvm.hpp>
#include <iostream>
#include <stdexcept>

static void check(bool passed) {
    if (!passed) throw std::runtime_error("unexpected API result");
}

int main(int argc, char** argv) try {
    check(argc == 2);
    cuda_libsvm::Settings settings;
    settings.minmax = true;
    // Same default search and near-boundary inputs as the CLI export test.
    const auto scaled = cuda_libsvm::train(argv[1], settings);
    check(scaled.predict({1.5, -0.6857172}) == 1);
    check(scaled.predict({1.5, -0.6857174}) == -1);
    settings.costs = {8, 2};
    settings.gammas = {0.5, 0.125};
    settings.folds = 3;
    auto first = cuda_libsvm::train(argv[1], settings);
    check(first.features() == 2 && first.fold_ids().size() == 12);
    check(first.ranges().size() == 2 && first.ranges()[0].minimum == -5);
    check(first.ranges()[1].maximum == 2 && first.scores().size() == 4);
    check(first.best().correct == 12 && first.best().c == 2 && first.best().gamma == .125);
    // A failed reader must propagate its error and leave subsequent jobs usable.
    try {
        cuda_libsvm::train("", settings);
        return 1;
    } catch (const std::runtime_error& error) {
        check(std::string(error.what()).find("cannot open input") == 0);
    }
    settings.minmax = false;
    auto second = cuda_libsvm::train(argv[1], settings);
    check(first.fold_ids() == second.fold_ids() && second.ranges().empty());
    check(second.predict({3., 1.}) == 1 && second.predict({-3., -1.}) == -1);
    check(first.predict({3., 1.}) == 1 && first.predict({-3., -1.}) == -1);
    try {
        first.predict({1.});
        return 1;
    } catch (const std::invalid_argument&) {}
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
