cmake_minimum_required(VERSION 3.18)
project(struct_guard_cpp_scanner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_CMAKE_RES
)
if(NOT PYBIND11_CMAKE_RES EQUAL 0)
    message(FATAL_ERROR "Failed to locate pybind11 CMake directory via Python3")
endif()

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_cpp_scanner scanner.cpp)
target_include_directories(_cpp_scanner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(_cpp_scanner PRIVATE -O3 -Wall -Wextra)
