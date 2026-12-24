cmake_minimum_required(VERSION 3.18)
project(WeightLab LANGUAGES CXX)
# Keep the documented single- and multi-config launcher paths stable from the root.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_subdirectory(studio-native)
