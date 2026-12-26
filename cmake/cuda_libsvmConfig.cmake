include(CMakeFindDependencyMacro)
find_dependency(OpenMP COMPONENTS CXX)
find_dependency(CUDAToolkit)
include("${CMAKE_CURRENT_LIST_DIR}/cuda_libsvmTargets.cmake")
