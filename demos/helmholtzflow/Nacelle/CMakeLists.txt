cmake_minimum_required(VERSION 3.0 FATAL_ERROR)

project(demo CXX)

include(${CMAKE_CURRENT_SOURCE_DIR}/../../demos.cmake)

add_executable(demo main25D_PML.cpp myFunctions.cpp ${EXTRA_INCS})
target_link_libraries(demo ${EXTRA_LIBS})
