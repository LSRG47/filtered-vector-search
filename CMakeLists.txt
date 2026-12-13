cmake_minimum_required(VERSION 3.20)
project(filtered_vector_search CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
if(HAS_MARCH_NATIVE)
  add_compile_options(-march=native)
endif()
add_compile_options(-Wall -Wextra)

# Debug builds with AddressSanitizer + UndefinedBehaviorSanitizer catch memory and UB bugs at runtime.
option(ENABLE_SANITIZERS "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(ENABLE_SANITIZERS)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

# ThreadSanitizer build: catches data races in the parallel index build.
option(ENABLE_TSAN "Build with ThreadSanitizer" OFF)
if(ENABLE_TSAN)
  add_compile_options(-fsanitize=thread -g)
  add_link_options(-fsanitize=thread)
endif()

find_package(Threads REQUIRED)

add_library(vs src/brute_force.cpp src/hnsw.cpp src/filtered.cpp)
target_include_directories(vs PUBLIC src)
target_link_libraries(vs PUBLIC Threads::Threads)

add_executable(bench bench/main.cpp)
target_link_libraries(bench PRIVATE vs)

add_executable(hnsw_bench bench/hnsw_bench.cpp)
target_link_libraries(hnsw_bench PRIVATE vs)

add_executable(filtered_bench bench/filtered_bench.cpp)
target_link_libraries(filtered_bench PRIVATE vs)

enable_testing()
add_executable(test_brute_force tests/test_brute_force.cpp)
target_link_libraries(test_brute_force PRIVATE vs)
add_test(NAME brute_force COMMAND test_brute_force)

add_executable(test_hnsw tests/test_hnsw.cpp)
target_link_libraries(test_hnsw PRIVATE vs)
add_test(NAME hnsw COMMAND test_hnsw)

add_executable(test_filtered tests/test_filtered.cpp)
target_link_libraries(test_filtered PRIVATE vs)
add_test(NAME filtered COMMAND test_filtered)
