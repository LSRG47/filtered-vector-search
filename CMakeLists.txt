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

add_library(vs src/brute_force.cpp)
target_include_directories(vs PUBLIC src)

add_executable(bench bench/main.cpp)
target_link_libraries(bench PRIVATE vs)
