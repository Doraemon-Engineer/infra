cmake_minimum_required(VERSION 3.20)
project(fast_scale LANGUAGES CXX)

find_package(Python COMPONENTS Interpreter Development REQUIRED)

# 从当前 Python 环境查询 pybind11 的 CMake 配置目录（pip 安装的位置不在 CMake 默认搜索路径里）
if(NOT pybind11_DIR)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(fast_scale scale.cpp)
foreach(_cfg "" _DEBUG _RELEASE _RELWITHDEBINFO _MINSIZEREL)
  set_target_properties(fast_scale PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY${_cfg} "${CMAKE_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY${_cfg} "${CMAKE_BINARY_DIR}")
endforeach()
target_compile_features(fast_scale PRIVATE cxx_std_17)
