# GPU engine, built only with ENABLE_GPU=ON (see the top-level CMakeLists.txt,
# which enables the HIP or CUDA language). The device code goes into the
# static library openEMS_gpu_kernels; host code talks to it only through the
# POD facade gpu_backend.h, so libopenEMS itself stays plain C++11.
#
# Standalone mode: configured as its own project (cmake -S FDTD/gpu), this file
# builds only openEMS_gpu_kernels, the kernel unit tests and bench_core. That
# needs no boost, CSXCAD, HDF5 or VTK, only the GPU toolchain and a C++
# compiler, e.g. on a CUDA machine:
#   cmake -S FDTD/gpu -B build-gpu -DGPU_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=120
#   cmake --build build-gpu -j && (cd build-gpu && ctest)
# The tests that need libopenEMS (test_flatten, test_energy_model) are left out.

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.21...3.31)
  project(openEMS_gpu_kernels CXX)
  set(_gpu_standalone ON)
  # The defaults of the top-level CMakeLists.txt.
  set(CMAKE_CXX_STANDARD 11)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Set to either \"Release\" or \"Debug\"" FORCE)
  endif()
  option(ENABLE_FLUSH_TO_ZERO "Flush denormal floating point values to zero in the engines" ON)
  set(GPU_BACKEND HIP CACHE STRING "GPU backend: HIP or CUDA")
  option(GPU_HIP_USE_HIPCC "Compile the HIP kernels with hipcc instead of CMake's HIP language" OFF)
  option(GPU_WARNINGS_AS_ERRORS "Standalone mode: compile the kernels and tests with all warnings as errors" OFF)
  if(GPU_BACKEND STREQUAL "CUDA" AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
  endif()
  if(GPU_BACKEND STREQUAL "HIP" OR GPU_BACKEND STREQUAL "CUDA")
    if(NOT (GPU_BACKEND STREQUAL "HIP" AND GPU_HIP_USE_HIPCC))
      enable_language(${GPU_BACKEND})
    endif()
  endif()
  if(GPU_WARNINGS_AS_ERRORS)
    if(GPU_BACKEND STREQUAL "CUDA")
      add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Werror all-warnings>"
                          "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler -Wall,-Werror>")
    else()
      add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:-Wall;-Werror>")
    endif()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Werror>")
  endif()
  message(STATUS "GPU kernel library standalone, backend ${GPU_BACKEND}")
endif()

set(GPU_KERNEL_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/gpu_backend.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/kernels_core.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/kernels_ext.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/kernels_reduce.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/kernels_gather.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/kernels_fd.cu
)
set(GPU_KERNEL_HEADERS
  ${CMAKE_CURRENT_SOURCE_DIR}/gpu_runtime.h
  ${CMAKE_CURRENT_SOURCE_DIR}/gpu_backend.h
)

# Host side of the engine: ordinary C++11 compiled into libopenEMS with the
# rest of the solver, talking to the device only through gpu_backend.h.
if(NOT _gpu_standalone)
set(SOURCES
  ${SOURCES}
  ${CMAKE_CURRENT_SOURCE_DIR}/operator_gpu.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_interface_gpu.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_excitation.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_tfsf.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_upml.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_lumpedrlc.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_mur.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_absorbing_bc.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_dispersive.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_debye.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_steadystate.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/engine_gpu_ext_cylinder.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/processfields_fd_gpu.cpp
  PARENT_SCOPE
)
endif()

# Device floating point must round like the CPU engines: no contraction into
# FMA (HIP contracts by default), IEEE division, and denormals flushed exactly
# when the CPU engines flush them (ENABLE_FLUSH_TO_ZERO).
string(TOUPPER "${CMAKE_BUILD_TYPE}" _gpu_cfg)
if(GPU_BACKEND STREQUAL "HIP")
  set(GPU_DEVICE_FLAGS -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt)
  if(ENABLE_FLUSH_TO_ZERO)
    list(APPEND GPU_DEVICE_FLAGS -fgpu-flush-denormals-to-zero)
  else()
    list(APPEND GPU_DEVICE_FLAGS -fno-gpu-flush-denormals-to-zero)
  endif()
  if(NOT CMAKE_HIP_ARCHITECTURES)
    message(FATAL_ERROR "ENABLE_GPU: set CMAKE_HIP_ARCHITECTURES, e.g. gfx1100")
  endif()
  set(GPU_ARCHS ${CMAKE_HIP_ARCHITECTURES})
  set(_gpu_arch_flags)
  foreach(_arch ${GPU_ARCHS})
    list(APPEND _gpu_arch_flags --offload-arch=${_arch})
  endforeach()
  if(GPU_HIP_USE_HIPCC)
    find_program(HIPCC_EXECUTABLE hipcc REQUIRED)
    get_filename_component(GPU_ROCM_ROOT ${HIPCC_EXECUTABLE} REALPATH)
    get_filename_component(GPU_ROCM_ROOT ${GPU_ROCM_ROOT} DIRECTORY)
    get_filename_component(GPU_ROCM_ROOT ${GPU_ROCM_ROOT} DIRECTORY)
    if(NOT DEFINED CMAKE_HIP_FLAGS_${_gpu_cfg})
      set(CMAKE_HIP_FLAGS_${_gpu_cfg} "-O3")	# no HIP language, so no defaults
    endif()
  else()
    get_filename_component(GPU_ROCM_ROOT ${CMAKE_HIP_COMPILER_ROCM_ROOT} REALPATH)
  endif()
  # clang searches the ROCm headers after /usr/include, so a distribution
  # HIP there (Ubuntu's 5.7) would shadow the compiler's own ROCm.
  set(_gpu_rocm_include)
  if(NOT GPU_ROCM_ROOT STREQUAL "/usr")
    set(_gpu_rocm_include -isystem ${GPU_ROCM_ROOT}/include)
  endif()
  message(STATUS "GPU ROCm: ${GPU_ROCM_ROOT}")
  set(_gpu_base_flags "${CMAKE_HIP_FLAGS} ${CMAKE_HIP_FLAGS_${_gpu_cfg}}")
elseif(GPU_BACKEND STREQUAL "CUDA")
  set(GPU_DEVICE_FLAGS --fmad=false -prec-div=true -prec-sqrt=true)
  if(ENABLE_FLUSH_TO_ZERO)
    list(APPEND GPU_DEVICE_FLAGS -ftz=true)
  else()
    list(APPEND GPU_DEVICE_FLAGS -ftz=false)
  endif()
  set(GPU_ARCHS ${CMAKE_CUDA_ARCHITECTURES})
  set(_gpu_arch_flags)
  foreach(_arch ${GPU_ARCHS})
    list(APPEND _gpu_arch_flags -arch=sm_${_arch})
  endforeach()
  set(_gpu_base_flags "${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${_gpu_cfg}}")
else()
  message(FATAL_ERROR "GPU_BACKEND must be HIP or CUDA, not '${GPU_BACKEND}'")
endif()

# The flags are also compiled into the library, so test_backend can print
# them next to the behaviour it measures.
string(REPLACE ";" " " _gpu_flags_str "${_gpu_base_flags} ${GPU_DEVICE_FLAGS} ${_gpu_arch_flags}")
string(REGEX REPLACE "  +" " " _gpu_flags_str "${_gpu_flags_str}")
string(STRIP "${_gpu_flags_str}" OPENEMS_GPU_DEVICE_FLAGS)
string(REPLACE ";" "," OPENEMS_GPU_ARCHS "${GPU_ARCHS}")
if(ENABLE_FLUSH_TO_ZERO)
  set(OPENEMS_GPU_FTZ 1)
else()
  set(OPENEMS_GPU_FTZ 0)
endif()
set(GPU_BUILD_INFO_DIR ${CMAKE_CURRENT_BINARY_DIR}/include)
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/gpu_build_info.h.in ${GPU_BUILD_INFO_DIR}/gpu_build_info.h @ONLY)
message(STATUS "GPU ${GPU_BACKEND} device flags: ${OPENEMS_GPU_DEVICE_FLAGS}")

if(GPU_BACKEND STREQUAL "HIP" AND GPU_HIP_USE_HIPCC)
  # Fallback for a ROCm layout CMake's HIP language cannot handle: compile
  # each kernel source with hipcc and archive the objects.
  separate_arguments(_hip_user_flags UNIX_COMMAND "${_gpu_base_flags}")
  set(_hipcc_flags -std=c++17 -fPIC ${_gpu_arch_flags} ${GPU_DEVICE_FLAGS} ${_gpu_rocm_include}
    -I${CMAKE_CURRENT_SOURCE_DIR} -I${GPU_BUILD_INFO_DIR})
  set(_gpu_objects)
  foreach(_src ${GPU_KERNEL_SOURCES})
    get_filename_component(_name ${_src} NAME_WE)
    set(_obj ${CMAKE_CURRENT_BINARY_DIR}/hipcc/${_name}.o)
    add_custom_command(OUTPUT ${_obj}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/hipcc
      COMMAND ${HIPCC_EXECUTABLE} ${_hip_user_flags} ${_hipcc_flags} -c ${_src} -o ${_obj}
      DEPENDS ${_src} ${GPU_KERNEL_HEADERS} ${GPU_BUILD_INFO_DIR}/gpu_build_info.h
      COMMENT "hipcc ${_name}.cu"
      VERBATIM)
    list(APPEND _gpu_objects ${_obj})
  endforeach()
  add_library(openEMS_gpu_kernels STATIC ${_gpu_objects})
  set_target_properties(openEMS_gpu_kernels PROPERTIES LINKER_LANGUAGE CXX)
else()
  add_library(openEMS_gpu_kernels STATIC ${GPU_KERNEL_SOURCES})
  set_source_files_properties(${GPU_KERNEL_SOURCES} PROPERTIES LANGUAGE ${GPU_BACKEND})
  target_include_directories(openEMS_gpu_kernels PRIVATE ${GPU_BUILD_INFO_DIR})
  target_compile_options(openEMS_gpu_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:${GPU_BACKEND}>:${GPU_DEVICE_FLAGS}>)
  if(_gpu_rocm_include)
    target_compile_options(openEMS_gpu_kernels BEFORE PRIVATE
      "$<$<COMPILE_LANGUAGE:HIP>:${_gpu_rocm_include}>")
  endif()
  set_target_properties(openEMS_gpu_kernels PROPERTIES
    ${GPU_BACKEND}_STANDARD 17
    ${GPU_BACKEND}_STANDARD_REQUIRED ON)
endif()
set_target_properties(openEMS_gpu_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(openEMS_gpu_kernels INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

# The runtime is linked, its compile definitions are not: consumers only see
# gpu_backend.h.
if(GPU_BACKEND STREQUAL "HIP")
  # The ROCm that belongs to the compiler first, not another one on the
  # system paths (Ubuntu ships a ROCm 5.7 in /usr).
  find_package(hip CONFIG REQUIRED HINTS ${GPU_ROCM_ROOT})
  message(STATUS "GPU HIP runtime: ${hip_DIR}")
  target_link_libraries(openEMS_gpu_kernels PRIVATE hip::host)
else()
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(openEMS_gpu_kernels PRIVATE CUDA::cudart_static)
endif()

if(_gpu_standalone)
  enable_testing()
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../tests/gpu/unit ${CMAKE_CURRENT_BINARY_DIR}/tests/gpu/unit)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../tests/gpu/bench ${CMAKE_CURRENT_BINARY_DIR}/tests/gpu/bench)
endif()
