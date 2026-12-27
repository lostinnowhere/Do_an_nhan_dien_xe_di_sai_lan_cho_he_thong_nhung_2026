cmake_minimum_required(VERSION 3.16)
project(laneguard_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Thư viện: OpenCV (đọc video, xử lý ảnh), ONNX Runtime (suy luận YOLO), Threads.
find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

# ONNX Runtime: dùng biến môi trường ONNXRUNTIME_ROOT hoặc mặc định /opt/onnxruntime.
if(DEFINED ENV{ONNXRUNTIME_ROOT})
  set(ORT_ROOT $ENV{ONNXRUNTIME_ROOT})
else()
  set(ORT_ROOT /opt/onnxruntime)
endif()
message(STATUS "ONNX Runtime root: ${ORT_ROOT}")

add_library(laneguard_core
  src/config.cpp
  src/lanes.cpp
  src/detector.cpp
  src/tracker.cpp
  src/writer.cpp
)

# Tối ưu riêng cho Raspberry Pi 5 (Cortex-A76). Bật khi build cho Pi 5:
#   cmake -B build -S . -DLANEGUARD_PI5=ON
option(LANEGUARD_PI5 "Tối ưu cho Raspberry Pi 5 (Cortex-A76)" OFF)
if(LANEGUARD_PI5)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(laneguard_core PUBLIC -mcpu=cortex-a76 -mtune=cortex-a76)
    message(STATUS "Pi 5 optimization: -mcpu=cortex-a76")
  else()
    message(WARNING "LANEGUARD_PI5 chỉ có tác dụng khi build ARM64")
  endif()
endif()
target_include_directories(laneguard_core PUBLIC
  src
  third_party
  ${ORT_ROOT}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(laneguard_core PUBLIC
  ${ORT_ROOT}/lib/libonnxruntime.so
  ${OpenCV_LIBS}
  Threads::Threads
)

add_executable(laneguard_cpp src/main.cpp)
target_link_libraries(laneguard_cpp PRIVATE laneguard_core)
set_target_properties(laneguard_cpp PROPERTIES
  BUILD_RPATH "${ORT_ROOT}/lib"
  INSTALL_RPATH "${ORT_ROOT}/lib"
)

enable_testing()
add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE laneguard_core)
add_test(NAME core COMMAND test_core)
