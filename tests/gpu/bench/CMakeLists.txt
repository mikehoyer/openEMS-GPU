# Kernel benchmarks (ENABLE_GPU only). Built, not registered with ctest: their
# numbers depend on what else the GPU is doing. Run them by hand, e.g.
#   ./bench_core --device auto --min-gbps 650

add_executable(bench_core bench_core.cpp)
target_link_libraries(bench_core openEMS_gpu_kernels)
set_target_properties(bench_core PROPERTIES LINKER_LANGUAGE CXX)
