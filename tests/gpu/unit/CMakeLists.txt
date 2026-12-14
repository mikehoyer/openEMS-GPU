# Kernel unit tests (ENABLE_GPU only): plain host programs linked against
# openEMS_gpu_kernels, run with ctest from the build directory.

# Device used by the tests: an index, pci:BB[:DD], or auto (the first device
# that drives no display). OPENEMS_GPU_TEST_DEVICE overrides auto at run time.
SET(GPU_TEST_DEVICE auto CACHE STRING "GPU for the unit tests: index, pci:BB[:DD] or auto")

add_executable(test_backend test_backend.cpp)
target_link_libraries(test_backend openEMS_gpu_kernels)
set_target_properties(test_backend PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_backend COMMAND test_backend --device ${GPU_TEST_DEVICE})
set_tests_properties(test_backend PROPERTIES TIMEOUT 300)

# Core E/H kernels vs the scalar reference ref_fdtd.h, bitwise. The reference
# must round like the CPU engines: no FMA contraction, no fast math.
add_executable(test_core test_core.cpp)
target_link_libraries(test_core openEMS_gpu_kernels)
target_compile_options(test_core PRIVATE -ffp-contract=off -fno-fast-math)
set_target_properties(test_core PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_core COMMAND test_core --device ${GPU_TEST_DEVICE})
set_tests_properties(test_core PROPERTIES TIMEOUT 600)

# Excitation kernel vs ref_excitation (ref_fdtd.h), bitwise, with entries
# sharing a target (the serialized path).
add_executable(test_excitation test_excitation.cpp)
target_link_libraries(test_excitation openEMS_gpu_kernels)
target_compile_options(test_excitation PRIVATE -ffp-contract=off -fno-fast-math)
set_target_properties(test_excitation PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_excitation COMMAND test_excitation --device ${GPU_TEST_DEVICE})
set_tests_properties(test_excitation PROPERTIES TIMEOUT 300)

# UPML fused into the core kernels vs the CPU sequence UPML pre, core, UPML
# post (ref_step_upml), bitwise over 300 steps, fluxes included.
add_executable(test_upml test_upml.cpp)
target_link_libraries(test_upml openEMS_gpu_kernels)
target_compile_options(test_upml PRIVATE -ffp-contract=off -fno-fast-math)
set_target_properties(test_upml PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_upml COMMAND test_upml --device ${GPU_TEST_DEVICE})
set_tests_properties(test_upml PROPERTIES TIMEOUT 600)

# Lumped RLC kernels vs ref_rlc (ref_fdtd.h), bitwise over 300 steps, the
# state included, with entries sharing field values.
add_executable(test_lumpedrlc test_lumpedrlc.cpp)
target_link_libraries(test_lumpedrlc openEMS_gpu_kernels)
target_compile_options(test_lumpedrlc PRIVATE -ffp-contract=off -fno-fast-math)
set_target_properties(test_lumpedrlc PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_lumpedrlc COMMAND test_lumpedrlc --device ${GPU_TEST_DEVICE})
set_tests_properties(test_lumpedrlc PROPERTIES TIMEOUT 300)

# Mur ABC kernels vs ref_mur (ref_fdtd.h), bitwise over 300 steps, the
# state included, with all six faces active (shared edges).
add_executable(test_mur test_mur.cpp)
target_link_libraries(test_mur openEMS_gpu_kernels)
target_compile_options(test_mur PRIVATE -ffp-contract=off -fno-fast-math)
set_target_properties(test_mur PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_mur COMMAND test_mur --device ${GPU_TEST_DEVICE})
set_tests_properties(test_mur PROPERTIES TIMEOUT 300)

# Lorentz/Drude voltage ADE kernels vs ref_disp (ref_fdtd.h), bitwise over
# 300 steps, the state included, with orders sharing field values.
add_executable(test_dispersive test_dispersive.cpp)
target_link_libraries(test_dispersive openEMS_gpu_kernels)
target_compile_options(test_dispersive PRIVATE -ffp-contract=off -fno-fast-math)
set_target_properties(test_dispersive PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_dispersive COMMAND test_dispersive --device ${GPU_TEST_DEVICE})
set_tests_properties(test_dispersive PROPERTIES TIMEOUT 300)

# Energy reduction vs the basic engine's CalcFastEnergy loop (ref_energy) and
# a long double sum: relative error <= 1e-12, repeatable bit for bit.
add_executable(test_energy test_energy.cpp)
target_link_libraries(test_energy openEMS_gpu_kernels)
target_compile_options(test_energy PRIVATE -ffp-contract=off -fno-fast-math)
set_target_properties(test_energy PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_energy COMMAND test_energy --device ${GPU_TEST_DEVICE})
set_tests_properties(test_energy PROPERTIES TIMEOUT 300)

# Frequency-domain dump kernels vs ref_fd_* (ref_fdtd.h): E and H, every
# interpolation, accumulators bitwise after 21 samples (batches of 8).
add_executable(test_fd test_fd.cpp)
target_link_libraries(test_fd openEMS_gpu_kernels)
target_compile_options(test_fd PRIVATE -ffp-contract=off -fno-fast-math)
set_target_properties(test_fd PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_fd COMMAND test_fd --device ${GPU_TEST_DEVICE})
set_tests_properties(test_fd PROPERTIES TIMEOUT 300)

# Footprint gather of the host mirror: gathered values equal the device
# values bit for bit (NaN payloads and subnormals included).
add_executable(test_gather test_gather.cpp)
target_link_libraries(test_gather openEMS_gpu_kernels)
set_target_properties(test_gather PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME test_gather COMMAND test_gather --device ${GPU_TEST_DEVICE})
set_tests_properties(test_gather PROPERTIES TIMEOUT 300)

# Operator_GPU/Engine_GPU through libopenEMS: model XML files set up with
# --engine=gpu; the uploaded coefficients must equal the operator's bitwise.
# The XML comes from the model zoo, written by a python that has the openEMS
# package (by default the venv of the install prefix, see build_prefix.sh).
# Not built by the standalone kernel project (cmake -S FDTD/gpu), which has
# no libopenEMS.
if(NOT TARGET openEMS)
  message(STATUS "No libopenEMS (standalone kernel build): test_flatten and test_energy_model left out")
  return()
endif()
add_executable(test_flatten test_flatten.cpp)
target_link_libraries(test_flatten openEMS)
add_executable(test_energy_model test_energy_model.cpp)
target_link_libraries(test_energy_model openEMS)
target_compile_options(test_energy_model PRIVATE -ffp-contract=off -fno-fast-math)
set(_gpu_test_python_default "")
if(EXISTS "${CMAKE_INSTALL_PREFIX}/venv/bin/python")
  set(_gpu_test_python_default "${CMAKE_INSTALL_PREFIX}/venv/bin/python")
endif()
SET(GPU_TEST_PYTHON "${_gpu_test_python_default}" CACHE FILEPATH
  "python with the openEMS package, writes the model XML for test_flatten (empty: test not registered)")
if(GPU_TEST_PYTHON)
  set(_flatten_dir ${CMAKE_CURRENT_BINARY_DIR}/flatten)
  add_test(NAME test_flatten_models
    COMMAND ${GPU_TEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/write_model_xml.py --out ${_flatten_dir}
            lumped_port_r:R25 pml_box
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(test_flatten_models PROPERTIES FIXTURES_SETUP flatten_models TIMEOUT 300)
  add_test(NAME test_flatten
    COMMAND test_flatten --device ${GPU_TEST_DEVICE} ${_flatten_dir}/lumped_port_r_R25.xml ${_flatten_dir}/pml_box.xml
    WORKING_DIRECTORY ${_flatten_dir})
  set_tests_properties(test_flatten PROPERTIES FIXTURES_REQUIRED flatten_models TIMEOUT 600)
  # The end-criteria energy in a running simulation (lossy_cavity): device
  # reduction vs Engine_Interface_FDTD::CalcFastEnergy on the full mirror at
  # 10 checkpoints, twice, bit-identical between the runs.
  set(_energy_dir ${CMAKE_CURRENT_BINARY_DIR}/energy)
  add_test(NAME test_energy_models
    COMMAND ${GPU_TEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/write_model_xml.py --out ${_energy_dir} lossy_cavity
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(test_energy_models PROPERTIES FIXTURES_SETUP energy_models TIMEOUT 300)
  add_test(NAME test_energy_model
    COMMAND test_energy_model --device ${GPU_TEST_DEVICE} --checkpoints 10 --runs 2 ${_energy_dir}/lossy_cavity.xml
    WORKING_DIRECTORY ${_energy_dir})
  set_tests_properties(test_energy_model PROPERTIES FIXTURES_REQUIRED energy_models TIMEOUT 600)
else()
  message(STATUS "GPU_TEST_PYTHON not set: test_flatten is built but not registered with ctest")
endif()
