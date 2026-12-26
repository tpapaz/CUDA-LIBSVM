#include <cuda_libsvm.hpp>
#include <iostream>

int main(int argc, char** argv) try {
    if (argc != 3) {
        std::cerr << "usage: train_example train.svm output.model\n";
        return 2;
    }
    cuda_libsvm::Settings settings;
    settings.minmax = true;
    auto model = cuda_libsvm::train(argv[1], settings);
    const auto best = model.best();
    std::cout << "C=" << best.c << " gamma=" << best.gamma
              << " correct=" << best.correct << '/' << model.fold_ids().size() << '\n';
    model.save(argv[2]);
    // The example dataset has two features. Supply unscaled values.
    if (model.features() == 2)
        std::cout << "prediction=" << model.predict({3., 1.}) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
