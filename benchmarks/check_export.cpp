// Untimed check. Refit the selected candidate using only the public API.
// The caller compares model and range bytes with the timed pilot export.
#include <cuda_libsvm.hpp>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

int main(int argc, char** argv) try {
    if (argc != 5) throw std::invalid_argument("expected dataset C gamma output");
    const std::string name = argv[1];
    cuda_libsvm::Settings settings;
    settings.minmax = name == "automatic";
    settings.costs = {std::stod(argv[2])};
    settings.gammas = {std::stod(argv[3])};
    const auto model = cuda_libsvm::train(name + ".svm", settings);
    model.save(argv[4]);
    std::ifstream held(name + ".held");
    std::string line;
    while (std::getline(held, line)) {
        std::istringstream input(line);
        std::vector<double> x(model.features());
        int label, index;
        char colon;
        double value;
        if (!(input >> label)) throw std::runtime_error("missing label");
        while (input >> index) {
            if (!(input >> colon >> value) || colon != ':' || index <= 0)
                throw std::runtime_error("invalid feature");
            x.at(index - 1) = value;
        }
        if (!input.eof()) throw std::runtime_error("unexpected feature index");
        std::cout << model.predict(x) << '\n';
    }
    if (!held.eof()) throw std::runtime_error("could not read validation set");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
