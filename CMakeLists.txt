cmake_minimum_required(VERSION 3.16)
project(linux_ai_inference_service LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

set(ONNXRUNTIME_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Path to extracted onnxruntime-linux-x64 release")

if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "ONNX Runtime not found at ${ONNXRUNTIME_ROOT}. Run scripts/fetch_onnxruntime.sh first.")
endif()

add_executable(infer_service
  src/main.cpp
  src/inference_engine.cpp
)
target_include_directories(infer_service PRIVATE include "${ONNXRUNTIME_ROOT}/include")
target_link_libraries(infer_service PRIVATE Threads::Threads "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
set_target_properties(infer_service PROPERTIES
  BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
  INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib"
)
target_compile_options(infer_service PRIVATE -Wall -Wextra -Wpedantic -O2)

enable_testing()
find_package(Python3 COMPONENTS Interpreter QUIET)
add_executable(bounded_queue_test tests/bounded_queue_test.cpp)
target_include_directories(bounded_queue_test PRIVATE include)
target_link_libraries(bounded_queue_test PRIVATE Threads::Threads)
target_compile_options(bounded_queue_test PRIVATE -Wall -Wextra -Wpedantic -O2 -UNDEBUG)
add_test(NAME bounded_queue COMMAND bounded_queue_test)
if(Python3_Interpreter_FOUND AND EXISTS "${CMAKE_SOURCE_DIR}/models/tiny_mlp.onnx")
  add_test(NAME service_smoke
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/service_smoke.py"
      "$<TARGET_FILE:infer_service>" "${CMAKE_SOURCE_DIR}/models/tiny_mlp.onnx")
  set_tests_properties(service_smoke PROPERTIES TIMEOUT 15)
endif()
