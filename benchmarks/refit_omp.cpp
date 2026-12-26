#include <svm.h>

// Keep the two upstream builds' internal symbols and print callbacks separate.
#ifdef _WIN32
#define REFIT_API __declspec(dllexport)
#else
#define REFIT_API __attribute__((visibility("default")))
#endif

extern "C" REFIT_API svm_model* train_omp(const svm_problem* problem, const svm_parameter* params) {
    svm_set_print_string_function([](const char*) {});
    return svm_train(problem, params);
}

extern "C" REFIT_API void destroy_omp(svm_model** model) {
    svm_free_and_destroy_model(model);
}
