cmake_minimum_required(VERSION 3.0 FATAL_ERROR)

project(tuto CXX)

include(${CMAKE_CURRENT_SOURCE_DIR}/../../tutorial.cmake)

# The DtN driver exposes PETSc Mat objects to the tutorial, so link PETSc
# explicitly in addition to the gmshddm shared library.
if(PETSC_DIR)
  set(PETSC_ROOT ${PETSC_DIR})
else()
  set(PETSC_ROOT $ENV{PETSC_DIR})
endif()
if(PETSC_ARCH)
  set(PETSC_ARCH_NAME ${PETSC_ARCH})
else()
  set(PETSC_ARCH_NAME $ENV{PETSC_ARCH})
endif()
find_path(PETSC_INC petsc.h
  HINTS ${PETSC_ROOT}/include ${PETSC_ROOT}/${PETSC_ARCH_NAME}/include)
find_library(PETSC_LIB petsc
  HINTS ${PETSC_ROOT}/${PETSC_ARCH_NAME}/lib ${PETSC_ROOT}/lib)
if(NOT PETSC_INC OR NOT PETSC_LIB)
  message(FATAL_ERROR "PETSc was not found; set PETSC_DIR and PETSC_ARCH")
endif()

# With a non-MPI compiler, CMake's FindMPI cannot infer PETSc's MPI include
# directory. Read PETSc's exported include flags, as the existing DtN tutorial
# does, so this demo remains independently configurable.
set(PETSC_VARIABLES_FILE ${PETSC_ROOT}/${PETSC_ARCH_NAME}/conf/petscvariables)
if(EXISTS ${PETSC_VARIABLES_FILE})
  file(STRINGS ${PETSC_VARIABLES_FILE} PETSC_VARIABLES NEWLINE_CONSUME)
  string(REGEX MATCH "PETSC_CC_INCLUDES = [^\n\r]*" PETSC_ALL_INCLUDES ${PETSC_VARIABLES})
  string(REPLACE "PETSC_CC_INCLUDES = " "" PETSC_ALL_INCLUDES ${PETSC_ALL_INCLUDES})
  string(REPLACE "-I" "" PETSC_ALL_INCLUDES ${PETSC_ALL_INCLUDES})
  string(REPLACE " " ";" PETSC_ALL_INCLUDES ${PETSC_ALL_INCLUDES})
endif()

find_program(MPICXX_EXECUTABLE mpicxx)
if(NOT MPICXX_EXECUTABLE)
  message(FATAL_ERROR "mpicxx is required to build this MPI tutorial")
endif()
execute_process(COMMAND ${MPICXX_EXECUTABLE} --showme:incdirs
  OUTPUT_VARIABLE MPI_INCLUDE_DIRS OUTPUT_STRIP_TRAILING_WHITESPACE)
execute_process(COMMAND ${MPICXX_EXECUTABLE} --showme:libdirs
  OUTPUT_VARIABLE MPI_LIBRARY_DIRS OUTPUT_STRIP_TRAILING_WHITESPACE)
separate_arguments(MPI_INCLUDE_DIRS)
separate_arguments(MPI_LIBRARY_DIRS)
find_library(MPI_CXX_LIB mpi_cxx HINTS ${MPI_LIBRARY_DIRS})
find_library(MPI_LIB mpi HINTS ${MPI_LIBRARY_DIRS})
if(NOT MPI_CXX_LIB OR NOT MPI_LIB)
  message(FATAL_ERROR "MPI libraries were not found through mpicxx")
endif()

add_executable(tuto main.cpp)
target_include_directories(tuto PRIVATE ${PETSC_INC} ${PETSC_ROOT}/${PETSC_ARCH_NAME}/include ${PETSC_ALL_INCLUDES} ${MPI_INCLUDE_DIRS})
target_link_libraries(tuto PRIVATE ${EXTRA_LIBS} ${PETSC_LIB} ${MPI_CXX_LIB} ${MPI_LIB})
