cmake_minimum_required(VERSION 3.0 FATAL_ERROR)

project(demo CXX)

include(${CMAKE_CURRENT_SOURCE_DIR}/../../demos.cmake)

add_executable(demo main_pml.cpp ../../common/NacelleFunctions.cpp ../../common/Topology.cpp ${EXTRA_INCS})
target_link_libraries(demo ${EXTRA_LIBS})
