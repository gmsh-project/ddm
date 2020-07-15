cmake_minimum_required(VERSION 3.0 FATAL_ERROR)

project(fembem CXX)

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-std=c++11" HAVE_CXX11)
if(HAVE_CXX11)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11")
else()
  message(ERROR "The compiler ${CMAKE_CXX_COMPILER} has no C++11 support. Please use a different C++ compiler.")
endif()

check_cxx_compiler_flag("-Wall" HAVE_WALL)
if(HAVE_WALL)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
endif()

####
#   Mandatory libs
####

# Gmsh (Mandatory)

find_library(GMSH_LIB gmsh)
if(NOT GMSH_LIB)
  message(FATAL_ERROR "Could not find libgmsh")
endif(NOT GMSH_LIB)

find_path(GMSH_INC gmsh.h)
if(NOT GMSH_INC)
  message(FATAL_ERROR "Could not find gmsh.h")
endif(NOT GMSH_INC)

list(APPEND EXTRA_INCS ${GMSH_INC})
list(APPEND EXTRA_LIBS ${GMSH_LIB})

# GmshFem

find_library(GMSHFEM_LIB gmshfem)
if(NOT GMSHFEM_LIB)
  message(FATAL_ERROR "Could not find libgmshfem")
endif(NOT GMSHFEM_LIB)

find_path(GMSHFEM_INC gmshfem/GmshFem.h)
if(NOT GMSHFEM_INC)
  message(FATAL_ERROR "Could not find 'gmshfem/GmshFem.h'")
endif(NOT GMSHFEM_INC)

list(APPEND EXTRA_LIBS ${GMSHFEM_LIB})
list(APPEND EXTRA_INCS ${GMSHFEM_INC}/gmshfem)

# GmshDdm

find_library(GMSHDDM_LIB gmshddm)
if(NOT GMSHDDM_LIB)
  message(FATAL_ERROR "Could not find libgmshddm")
endif(NOT GMSHDDM_LIB)

find_path(GMSHDDM_INC gmshddm/GmshDdm.h)
if(NOT GMSHDDM_INC)
  message(FATAL_ERROR "Could not find 'gmshfem/GmshDdm.h'")
endif(NOT GMSHDDM_INC)

list(APPEND EXTRA_LIBS ${GMSHDDM_LIB})
list(APPEND EXTRA_INCS ${GMSHDDM_INC}/gmshddm)

# Eigen

list(APPEND EXTRA_INCS ../../../../contrib/eigen/Eigen ../../../../contrib/eigen/Eigen/src/Core/util/)

# OpenMP

find_package(OpenMP)
if(OPENMP_FOUND)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif(OPENMP_FOUND)

if(APPLE AND EXISTS "/usr/local/opt/libomp")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xpreprocessor -fopenmp -I/usr/local/opt/libomp/include")
  list(APPEND EXTRA_LIBS "-L/usr/local/opt/libomp/lib -lomp")
endif()

# Pybind11

add_subdirectory(pybind11)

include_directories(${EXTRA_INCS})
add_executable(fembem fembem.cpp ${EXTRA_INCS})
target_link_libraries(fembem ${EXTRA_LIBS} pybind11::embed)
