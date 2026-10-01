cmake_minimum_required(VERSION 3.16 FATAL_ERROR)

# if CMAKE_BUILD_TYPE is specified use it; otherwise set the default build type
# to "Release" prior to calling project()
if(DEFINED CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE ${CMAKE_BUILD_TYPE} CACHE STRING "Choose build type")
else()
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose build type")
endif()

project(gmshddm CXX)

include(CTest)
include(CheckLanguage)
enable_testing()

set(GMSHDDM_MAJOR_VERSION 1)
set(GMSHDDM_MINOR_VERSION 0)
set(GMSHDDM_PATCH_VERSION 0)
set(GMSHDDM_VERSION ${GMSHDDM_MAJOR_VERSION}.${GMSHDDM_MINOR_VERSION}.${GMSHDDM_PATCH_VERSION})

#----------------------------------
#
# S Y S T E M   C H E C K S
#
#----------------------------------

string(TIMESTAMP DATE "%Y%m%d")
if(NOT DATE)
  set(DATE "unknown")
endif()
set(GMSHDDM_DATE "${DATE}")

execute_process(COMMAND hostname OUTPUT_VARIABLE HOSTNAME OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT HOSTNAME)
  set(HOSTNAME "unknown")
endif()
set(GMSHDDM_HOST "${HOSTNAME}")

execute_process(COMMAND whoami OUTPUT_VARIABLE PACKAGER OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT PACKAGER)
  set(PACKAGER "unknown")
endif()
string(REPLACE "\\" " " PACKAGER ${PACKAGER})
set(GMSHDDM_PACKAGER "${PACKAGER}")

if(APPLE)
  set(GMSHDDM_OS "macOS")
elseif(CYGWIN OR MSYS)
  # detect if we use the MinGW compilers on Cygwin - if we do, handle the build
  # as a pure Windows build
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR
     CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -dumpmachine
                    OUTPUT_VARIABLE CXX_COMPILER_MACHINE
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(CXX_COMPILER_MACHINE MATCHES "mingw")
      set(GMSHDDM_OS "Windows")
      set(WIN32 1)
      add_definitions(-DWIN32)
      set(CMAKE_FIND_LIBRARY_PREFIXES "lib" "")
      set(CMAKE_FIND_LIBRARY_SUFFIXES ".a" ".so" ".lib" ".LIB" ".dll" ".DLL")
    endif()
  endif()
elseif(WIN32)
  set(GMSHFEM_OS "Windows")
  set(HAVE_WIN32 TRUE)
else()
  set(GMSHDDM_OS "${CMAKE_SYSTEM_NAME}")
endif()

#----------------------------------
#
# M A C R O S
#
#----------------------------------

macro(opt OPTION HELP VALUE)
  option(ENABLE_${OPTION} ${HELP} ${VALUE})
  set(OPT_TEXI "${OPT_TEXI}\n@item ENABLE_${OPTION}\n${HELP} (default: ${VALUE})")
endmacro()

macro(append_gmshddm_src DIRNAME FILES)
  foreach(FILE ${FILES})
    list(APPEND LIST src/${DIRNAME}/${FILE})
  endforeach()
  set(GMSHDDM_SRC ${GMSHDDM_SRC};${LIST} PARENT_SCOPE)
  set(GMSHDDM_DIRS ${GMSHDDM_DIRS};${DIRNAME} PARENT_SCOPE)
endmacro()

macro(set_config_option STRING VARNAME)
  set(${VARNAME} TRUE)
  list(APPEND CONFIG_OPTIONS ${STRING})
  message(STATUS "Found " ${STRING})
endmacro()

macro(set_config_options STRING VARNAMES)
  foreach(VARNAME ${VARNAMES})
    set(${VARNAME} TRUE)
  endforeach()
  list(APPEND CONFIG_OPTIONS ${STRING})
  message(STATUS "Found " ${STRING})
endmacro()

#----------------------------------
#
# O P T I O N S
#
#----------------------------------

set(CMAKE_CXX_STANDARD 17)

include(CheckCXXCompilerFlag)

check_cxx_compiler_flag("-Wall" HAVE_WALL)
if(HAVE_WALL)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
endif()

# until Eigen is updated
check_cxx_compiler_flag("-Wno-unused-but-set-variable" HAVE_UNUSED)
if(HAVE_UNUSED)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-but-set-variable")
endif()

# until Boost is updated and we remove all use of sprintf
check_cxx_compiler_flag("-Wno-deprecated-declarations" HAVE_DEPRECATED)
if(HAVE_DEPRECATED)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-declarations")
endif()

# remove "could not create compact unwind" linker warnings on macOS; but breaks
# exception handling
if(APPLE)
  #  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-no_compact_unwind")
endif()

opt(MPI "Enable MPI" OFF)
opt(OPENMP "Enable OpenMP" ON)
opt(MAGMA "Use magma" OFF)
opt(SYSTEM_CONTRIB "Use system versions of contrib libraries, when possible" OFF)

#----------------------------------
#
# A D D   D I R E C T O R I E S
#
#----------------------------------

add_subdirectory(src/common)
add_subdirectory(src/domain)
add_subdirectory(src/field)
add_subdirectory(src/problem)
add_subdirectory(src/problem/GPUBackends)
include_directories(src/common src/domain src/field src/problem src/problem/GPUBackends)

add_subdirectory(examples)
add_subdirectory(tutorials)
add_subdirectory(validations)

#----------------------------------
#
# O T H E R   L I B S
#
#----------------------------------

# Gmsh (Mandatory)

find_library(GMSH_LIB gmsh)
if(NOT GMSH_LIB)
  message(FATAL_ERROR "Could not find Gmsh library")
endif()

find_path(GMSH_INC gmsh.h)
if(NOT GMSH_INC)
  message(FATAL_ERROR "Could not find Gmsh header 'gmsh.h'")
endif()

set_config_option("Gmsh" HAVE_GMSH)

list(APPEND EXTRA_INCS ${GMSH_INC})
list(APPEND EXTRA_LIBS ${GMSH_LIB})

# GmshFEM (Mandatory)

find_library(GMSHFEM_LIB gmshfem)
if(NOT GMSHFEM_LIB)
  message(FATAL_ERROR "Could not find GmshFEM library")
endif()

find_path(GMSHFEM_INC gmshfem/GmshFem.h)
if(NOT GMSHFEM_INC)
  message(FATAL_ERROR "Could not find GmshFEM header 'GmshFem.h'")
endif()

set_config_option("GmshFEM" HAVE_GMSHFEM)

list(APPEND EXTRA_INCS ${GMSHFEM_INC} ${GMSHFEM_INC}/gmshfem)
list(APPEND EXTRA_LIBS ${GMSHFEM_LIB})

# Find Eigen if GmshFEM was not compiled with contrib Eigen

if(NOT EXISTS ${GMSHFEM_INC}/gmshfem/Eigen)
  find_path(EIGEN_INC "Eigen/Dense" PATH_SUFFIXES eigen3)
  if(EIGEN_INC)
    list(APPEND EXTRA_INCS ${EIGEN_INC})
  endif()
endif()

# PETSc (Mandatory)

if(PETSC_DIR)
    set(ENV_PETSC_DIR ${PETSC_DIR})
  else()
    set(ENV_PETSC_DIR $ENV{PETSC_DIR})
  endif()

  if(PETSC_ARCH)
    set(ENV_PETSC_ARCH ${PETSC_ARCH})
  else()
    set(ENV_PETSC_ARCH $ENV{PETSC_ARCH})
  endif()

  set(PETSC_POSSIBLE_CONF_FILES
      ${ENV_PETSC_DIR}/${ENV_PETSC_ARCH}/conf/petscvariables
      ${ENV_PETSC_DIR}/${ENV_PETSC_ARCH}/lib/petsc-conf/petscvariables
      ${ENV_PETSC_DIR}/${ENV_PETSC_ARCH}/lib/petsc/conf/petscvariables)

  foreach(FILE ${PETSC_POSSIBLE_CONF_FILES})
    if(EXISTS ${FILE})
      # old-style PETSc installations (using PETSC_DIR and PETSC_ARCH)
      message(STATUS "Using PETSc dir: ${ENV_PETSC_DIR}")
      message(STATUS "Using PETSc arch: ${ENV_PETSC_ARCH}")
      # find includes by parsing the petscvariables file
      file(STRINGS ${FILE} PETSC_VARIABLES NEWLINE_CONSUME)
    endif()
  endforeach()

  if(PETSC_VARIABLES)
    # try to find PETSC_CC_INCLUDES for PETSc >= 3.4
    string(REGEX MATCH "PETSC_CC_INCLUDES = [^\n\r]*" PETSC_PACKAGES_INCLUDES ${PETSC_VARIABLES})
    if(PETSC_PACKAGES_INCLUDES)
      string(REPLACE "PETSC_CC_INCLUDES = " "" PETSC_PACKAGES_INCLUDES ${PETSC_PACKAGES_INCLUDES})
    else()
      # try to find PETSC_PACKAGES_INCLUDES in older versions
      #list(APPEND EXTRA_INCS ${ENV_PETSC_DIR}/include) -> This might do funky stuff 
      list(APPEND EXTRA_INCS ${ENV_PETSC_DIR}/${ENV_PETSC_ARCH}/include)
      string(REGEX MATCH "PACKAGES_INCLUDES = [^\n\r]*" PETSC_PACKAGES_INCLUDES ${PETSC_VARIABLES})
      string(REPLACE "PACKAGES_INCLUDES = " "" PETSC_PACKAGES_INCLUDES ${PETSC_PACKAGES_INCLUDES})
    endif()

    if(PETSC_PACKAGES_INCLUDES)
      if(PETSC_PACKAGES_INCLUDES)
        string(REPLACE "-I" "" PETSC_PACKAGES_INCLUDES ${PETSC_PACKAGES_INCLUDES})
        string(REPLACE " " ";" PETSC_PACKAGES_INCLUDES ${PETSC_PACKAGES_INCLUDES})
        foreach(VAR ${PETSC_PACKAGES_INCLUDES})
          list(APPEND EXTRA_INCS ${VAR})
        endforeach()
      endif()
    endif()

    find_library(PETSC_LIBS petsc PATHS ${ENV_PETSC_DIR}/${ENV_PETSC_ARCH}/lib NO_DEFAULT_PATH)

    if(ENABLE_SLEPC)
      if(SLEPC_DIR)
        set(ENV_SLEPC_DIR ${SLEPC_DIR})
      else()
        set(ENV_SLEPC_DIR $ENV{SLEPC_DIR})
      endif()
      find_library(SLEPC_LIB slepc PATHS ${ENV_SLEPC_DIR}/${ENV_PETSC_ARCH}/lib NO_DEFAULT_PATH)
      if(SLEPC_LIB)
        find_path(SLEPC_INC "slepc.h" PATHS ${ENV_SLEPC_DIR} PATH_SUFFIXES include ${ENV_PETSC_ARCH}/include include/slepc NO_DEFAULT_PATH)
        if(SLEPC_INC)
          message(STATUS "Using SLEPc dir: ${ENV_SLEPC_DIR}")
          set_config_option("SLEPc" HAVE_SLEPC)
          list(APPEND EXTRA_LIBS ${SLEPC_LIB})
          list(APPEND EXTRA_INCS ${SLEPC_INC})
          find_path(SLEPC_INC2 "slepcconf.h" PATHS ${ENV_SLEPC_DIR} PATH_SUFFIXES ${ENV_PETSC_ARCH}/include NO_DEFAULT_PATH)
          if(SLEPC_INC2)
            list(APPEND EXTRA_INCS ${SLEPC_INC2})
          endif()
        endif()
      endif()
    endif()

    list(APPEND EXTRA_LIBS ${PETSC_LIBS})

    string(REGEX MATCH "PACKAGES_LIBS = [^\n\r]*" PLIBS ${PETSC_VARIABLES})
    if(PLIBS)
      string(REPLACE "PACKAGES_LIBS = " "" PLIBS ${PLIBS})
      string(STRIP ${PLIBS} PLIBS)
      list(APPEND EXTRA_LIBS "${PLIBS}")
    endif()

    string(REGEX MATCH "PETSC_EXTERNAL_LIB_BASIC = [^\n\r]*" PLIBS_BASIC ${PETSC_VARIABLES})
    if(PLIBS_BASIC)
      string(REPLACE "PETSC_EXTERNAL_LIB_BASIC = " "" PLIBS_BASIC ${PLIBS_BASIC})
      string(STRIP ${PLIBS_BASIC} PLIBS_BASIC)
      list(APPEND EXTRA_LIBS "${PLIBS_BASIC}")
    endif()

    string(REGEX MATCH "PCC_LINKER_LIBS = [^\n\r]*" LLIBS ${PETSC_VARIABLES})
    if(LLIBS)
      string(REPLACE "PCC_LINKER_LIBS = " "" LLIBS ${LLIBS})
      string(STRIP ${LLIBS} LLIBS)
      list(APPEND EXTRA_LIBS "${LLIBS}")
    endif()

    set_config_option("PETSc" HAVE_PETSC)
    list(APPEND EXTRA_LIBS ${PETSC_LIBS})
  else()
    find_library(PETSC_LIBS petsc)
    find_path(PETSC_INC "petsc.h" PATH_SUFFIXES include/petsc)
    if(PETSC_LIBS AND PETSC_INC)
      set_config_option("PETSc" HAVE_PETSC)
      list(APPEND EXTRA_LIBS ${PETSC_LIBS})
      list(APPEND EXTRA_INCS ${PETSC_INC})
    endif()
  endif()

# MPI

if(ENABLE_MPI)
  find_package(MPI)
  if(MPI_FOUND)
    list(APPEND EXTRA_INCS ${MPI_CXX_INCLUDE_PATH})
    list(APPEND EXTRA_LIBS ${MPI_CXX_LIBRARIES})
    set(CMAKE_C_COMPILER ${MPI_C_COMPILER})
    set(CMAKE_CXX_COMPILER ${MPI_CXX_COMPILER})
    set(CMAKE_Fortran_COMPILER ${MPI_Fortran_COMPILER})
    set_config_option("MPI" HAVE_MPI)
  endif()
endif()

# OpenMP

if(ENABLE_OPENMP)
  find_package(OpenMP)
  if(OPENMP_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
  endif()

  if(APPLE AND EXISTS "/usr/local/opt/libomp")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xpreprocessor -fopenmp -I/usr/local/opt/libomp/include")
    list(APPEND EXTRA_LIBS "-L/usr/local/opt/libomp/lib -lomp")
    set_config_option("OpenMP[Homebrew]" HAVE_OPENMP)
  elseif(APPLE AND EXISTS "/opt/local/lib/libomp")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xpreprocessor -fopenmp -I/opt/local/include/libomp")
    list(APPEND EXTRA_LIBS "-L/opt/local/lib/libomp -lomp")
    set_config_option("OpenMP[MacPorts]" HAVE_OPENMP)
  elseif(APPLE AND EXISTS "/opt/homebrew/opt/libomp")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include")
    list(APPEND EXTRA_LIBS "-L/opt/homebrew/opt/libomp/lib -lomp")
    set_config_option("OpenMP[Homebrew]" HAVE_OPENMP)
  else()
    if(OPENMP_FOUND)
      set_config_option("OpenMP" HAVE_OPENMP)
    endif()
  endif()
endif()

if(APPLE AND EXISTS "/usr/local/opt/libomp")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xpreprocessor -fopenmp -I/usr/local/opt/libomp/include")
  list(APPEND EXTRA_LIBS "-L/usr/local/opt/libomp/lib -lomp")
  set_config_option("OpenMP[Homebrew]" HAVE_OPENMP)
elseif(APPLE AND EXISTS "/opt/local/lib/libomp")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xpreprocessor -fopenmp -I/opt/local/include/libomp")
  list(APPEND EXTRA_LIBS "-L/opt/local/lib/libomp -lomp")
  set_config_option("OpenMP[MacPorts]" HAVE_OPENMP)
elseif(APPLE AND EXISTS "/opt/homebrew/opt/libomp")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include")
  list(APPEND EXTRA_LIBS "-L/opt/homebrew/opt/libomp/lib -lomp")
  set_config_option("OpenMP[Homebrew]" HAVE_OPENMP)
endif()


# MAGMA

if(ENABLE_MAGMA)
  SET(MAGMA_LIBRARIES)
  SET(MAGMA_INCLUDE_DIR)

  find_library(MAGMA_LIB magma
    HINTS $ENV{MAGMA_DIR} /usr/local
    PATH_SUFFIXES lib)

  find_path(MAGMA_INCLUDE_DIR magma_v2.h 
    HINTS $ENV{MAGMA_HOME} /usr/local
    PATH_SUFFIXES include)
  
  if(MAGMA_LIB AND MAGMA_INCLUDE_DIR)
    find_package(CUDA QUIET)
    find_package(CUDAToolkit QUIET)
    if(CUDA_FOUND)
      set_config_option("CUDA" USE_CUDA)
      message(STATUS "CUDA version: ${CUDA_VERSION}")
      set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -arch=sm_80") # Ajustez l'architecture selon vos besoins
      list(APPEND EXTRA_INCS ${CUDA_INCLUDE_DIRS})
      list(APPEND EXTRA_INCS ${CUDAToolkit_INCLUDE_DIRS})
      list(APPEND EXTRA_LIBS ${CUDA_LIBRARIES})
      list(APPEND EXTRA_LIBS ${CUDAToolkit_LIBRARIES})
      if(TARGET CUDA::cusparse)
        list(APPEND EXTRA_LIBS CUDA::cusparse)
      endif()
    else()
      message(STATUS "CUDA not found, searching for HIP")
      find_package( HIP QUIET)
      if (HIP_FOUND)
        set_config_option("HIP" USE_HIP)
        set(CMAKE_HIP_ARCHITECTURES gfx90a)
        message( STATUS "HIP Version ${HIP_VERSION}" )
        message( STATUS "HIP_INCLUDE_DIRS:   ${HIP_INCLUDE_DIRS}"   )
        message( STATUS "GPU_TARGET:  ${GPU_TARGET}"   )

        list(APPEND EXTRA_INCS ${HIP_INCLUDE_DIRS})
        list(APPEND EXTRA_LIBS ${HIP_LIBRARIES})
      else()
        message(WARNING "Neither CUDA nor HIP found ! Magma might not link properly ! Continuing ...")
      endif()
    endif()
    set_config_option("MAGMA" HAVE_MAGMA)
    list(APPEND EXTRA_LIBS ${MAGMA_LIB})
    list(APPEND EXTRA_INCS ${MAGMA_INCLUDE_DIR})
    message(STATUS "Found MAGMA library: ${MAGMA_LIB}")
    message(STATUS "Found MAGMA include: ${MAGMA_INCLUDE_DIR}")
#   set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -lmagma")
  else()
    message(WARNING "Could not find MAGMA library. Disabling MAGMA.")
  endif()
endif()

if (ENABLE_CUDSS)
  if (NOT CUDA_FOUND)
    find_package(CUDA QUIET)
    if (CUDA_FOUND)
      set_config_option("CUDA" USE_CUDA)
      message(STATUS "CUDA version: ${CUDA_VERSION}")
      set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -arch=sm_80") # Adjust architecture as needed
      list(APPEND EXTRA_INCS ${CUDA_INCLUDE_DIRS})
      list(APPEND EXTRA_LIBS ${CUDA_LIBRARIES})
    else()
      message(WARNING "CUDA not found, CUDSS will not be enabled.")
    endif()
  else()
    find_package(cudss CONFIG)
    if (cudss_FOUND)
      set_config_option("CUDSS" HAVE_CUDSS)
      set(cudssLib "${cudss_LIBRARY_DIR}/libcudss.so")
      list(APPEND EXTRA_LIBS ${cudssLib})
      list(APPEND EXTRA_INCS ${cudss_INCLUDE_DIRS})
      message(STATUS "Found CUDSS library: ${cudssLib}")
      message(STATUS "Found CUDSS include: ${cudss_INCLUDE_DIR}")
    else()
      message(WARNING "Could not find CUDSS library. Disabling CUDSS.")
    endif()
  endif()
endif()

if (ENABLE_ROCM)
  if (NOT HIP_FOUND)
    find_package( HIP QUIET)
    if (HIP_FOUND)
      set_config_option("HIP" USE_HIP)
      set(CMAKE_HIP_ARCHITECTURES gfx90a)
      message( STATUS "HIP Version ${HIP_VERSION}" )
      message( STATUS "HIP_INCLUDE_DIRS:   ${HIP_INCLUDE_DIRS}"   )
      message( STATUS "GPU_TARGET:  ${GPU_TARGET}"   )

      list(APPEND EXTRA_INCS ${HIP_INCLUDE_DIRS})
      list(APPEND EXTRA_LIBS ${HIP_LIBRARIES})
    else()
      message(WARNING "HIP not found, ROCm will not be enabled.")
    endif()
  endif()
  
  if (HIP_FOUND)
    find_package(rocsolver CONFIG)
    find_package(rocblas CONFIG)
    if (rocsolver_FOUND)
      list(APPEND EXTRA_LIBS roc::rocsolver)
      list(APPEND EXTRA_INCS ${rocsolver_INCLUDE_DIRS})
      message(STATUS "Found ROCm rocsolver library: rocsolver::rocsolver")
      message(STATUS "Found ROCm rocsolver include: ${rocsolver_INCLUDE_DIRS}")
    else()
      message(WARNING "Could not find ROCm rocsolver library. Disabling ROCm.")
    endif()
    if (rocblas_FOUND)
      list(APPEND EXTRA_LIBS roc::rocblas)
      list(APPEND EXTRA_INCS ${rocblas_INCLUDE_DIRS})
      message(STATUS "Found ROCm rocblas library: rocblas::rocblas")
      message(STATUS "Found ROCm rocblas include: ${rocblas_INCLUDE_DIRS}")
    else()
      message(WARNING "Could not find ROCm rocblas library. Disabling ROCm.")
    endif()
    if (rocblas_FOUND AND rocsolver_FOUND)
      set_config_option("ROCM" HAVE_ROCM)
    endif()
  endif()
endif()

if(ENABLE_SUPERLUDIST)
  SET(SUPERLUDIST_LIBRARIES)
  SET(SUPERLUDIST_INCLUDE_DIR)

  find_library(SUPERLUDIST_LIB superlu_dist
    HINTS $ENV{SUPERLUDIST_DIR} /usr/local
    PATH_SUFFIXES lib)

  find_path(SUPERLUDIST_INCLUDE_DIR superlu_defs.h 
    HINTS $ENV{SUPERLUDIST_HOME} /usr/local
    PATH_SUFFIXES include)
  
  if(SUPERLUDIST_LIB AND SUPERLUDIST_INCLUDE_DIR)
    if (NOT CUDA_FOUND AND NOT HIP_FOUND)
      find_package(CUDA QUIET)
      if(CUDA_FOUND)
        set_config_option("CUDA" USE_CUDA)
        message(STATUS "CUDA version: ${CUDA_VERSION}")
        set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -arch=sm_80") # Ajustez l'architecture selon vos besoins
        list(APPEND EXTRA_INCS ${CUDA_INCLUDE_DIRS})
        list(APPEND EXTRA_LIBS ${CUDA_LIBRARIES})
      else()
        message(STATUS "CUDA not found, searching for HIP")
        find_package( HIP QUIET)
        if (HIP_FOUND)
          set_config_option("HIP" USE_HIP)
          message( STATUS "HIP Version ${HIP_VERSION}" )
          message( STATUS "HIP_INCLUDE_DIRS:   ${HIP_INCLUDE_DIRS}"   )
          message( STATUS "GPU_TARGET:  ${GPU_TARGET}"   )

          list(APPEND EXTRA_INCS ${HIP_INCLUDE_DIRS})
          list(APPEND EXTRA_LIBS ${HIP_LIBRARIES})
        else()
          message(WARNING "Neither CUDA nor HIP found ! SUPERLUDIST might not link properly ! Continuing ...")
        endif()
      endif()
    endif()
    set_config_option("SUPERLUDIST" HAVE_SUPERLUDIST)
    list(APPEND EXTRA_LIBS ${SUPERLUDIST_LIB})
    list(APPEND EXTRA_INCS ${SUPERLUDIST_INCLUDE_DIR})
    message(STATUS "Found SUPERLUDIST library: ${SUPERLUDIST_LIB}")
    message(STATUS "Found SUPERLUDIST include: ${SUPERLUDIST_INCLUDE_DIR}")
#   set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -lsuperlu_dist")
  else()
    message(WARNING "Could not find SUPERLUDIST library. Disabling SUPERLUDIST.")
  endif()
endif()

#Ginkgo
if (ENABLE_GINKGO)
  if (NOT CUDA_FOUND)
    find_package(CUDA QUIET)
    if(CUDA_FOUND)
      set_config_option("CUDA" USE_CUDA)
      message(STATUS "CUDA version: ${CUDA_VERSION}")
      set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -arch=sm_80") # Ajustez l'architecture selon vos besoins
      list(APPEND EXTRA_INCS ${CUDA_INCLUDE_DIRS})
      list(APPEND EXTRA_LIBS ${CUDA_LIBRARIES})
    else()
      message(STATUS "CUDA not found, searching for HIP")
      find_package( HIP QUIET)
      if (HIP_FOUND)
        set_config_option("HIP" USE_HIP)
        message( STATUS "HIP Version ${HIP_VERSION}" )
        message( STATUS "HIP_INCLUDE_DIRS:   ${HIP_INCLUDE_DIRS}"   )
        message( STATUS "GPU_TARGET:  ${GPU_TARGET}"   )

        list(APPEND EXTRA_INCS ${HIP_INCLUDE_DIRS})
        list(APPEND EXTRA_LIBS ${HIP_LIBRARIES})
      else()
        message(WARNING "Neither CUDA nor HIP found ! Magma might not link properly ! Continuing ...")
      endif()
    endif()
  endif()
  find_package(Ginkgo CONFIG)
  if (Ginkgo_FOUND)
    set_config_option("GINKGO" HAVE_GINKGO)
    list(APPEND EXTRA_LIBS Ginkgo::ginkgo)
    list(APPEND EXTRA_INCS ${Ginkgo_INCLUDE_DIRS})
    message(STATUS "Found Ginkgo library: Ginkgo::ginkgo")
    message(STATUS "Found Ginkgo include: ${cudss_INCLUDE_DIR}")
  else()
    message(WARNING "Could not find Ginkgo library. Disabling Ginkgo.")
  endif()
endif()

if (DEFINED ENV{CRAY_MPICH_ROOTDIR})
  list(APPEND EXTRA_INCS "$ENV{MPICH_DIR}/include")
  link_directories("$ENV{MPICH_DIR}/lib")
  link_directories("$ENV{CRAY_MPICH_ROOTDIR}/gtl/lib")
  list(APPEND EXTRA_LIBS -lmpi_gtl_hsa)
endif() 

#----------------------------------
#
# F I N A L I Z E
#
#----------------------------------

#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-omit-frame-pointer")

list(SORT CONFIG_OPTIONS)
set(GMSHDDM_CONFIG_OPTIONS "")
foreach(OPT ${CONFIG_OPTIONS})
  set(GMSHDDM_CONFIG_OPTIONS "${GMSHDDM_CONFIG_OPTIONS} ${OPT}")
endforeach()

message(STATUS "")
message(STATUS "GmshDDM ${GMSHDDM_MAJOR_VERSION}.${GMSHDDM_MINOR_VERSION}.${GMSHDDM_PATCH_VERSION} has been configured with")
message(STATUS "")
message(STATUS " * Build type: " ${CMAKE_BUILD_TYPE})
message(STATUS " * Build options:" ${GMSHDDM_CONFIG_OPTIONS})
message(STATUS " * C++ compiler: " ${CMAKE_CXX_COMPILER})
message(STATUS " * C++ flags: " ${CMAKE_CXX_FLAGS})
message(STATUS " * Install prefix: " ${CMAKE_INSTALL_PREFIX})
message(STATUS "")

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/src/common/gmshddmDefines.h.in ${CMAKE_CURRENT_BINARY_DIR}/common/gmshddmDefines.h)

include_directories(${EXTRA_INCS} ${CMAKE_CURRENT_BINARY_DIR}/common/)

# shared lib

include(GNUInstallDirs)
set(GMSHDDM_LIB ${CMAKE_INSTALL_LIBDIR})
set(GMSHDDM_INC ${CMAKE_INSTALL_INCLUDEDIR}/gmshddm)

if(NOT APPLE)
  set(CMAKE_SKIP_RPATH TRUE)
endif()

file(GLOB_RECURSE HEADERS  src/common/*.h src/domain/*.h src/field/*.h src/function/*.h src/problem/*.h src/problem/GPUBackends/*.h src/topology/*.h ${CMAKE_CURRENT_BINARY_DIR}/common/gmshddmDefines.h)

add_library(shared SHARED ${GMSHDDM_SRC})
set_target_properties(shared PROPERTIES OUTPUT_NAME gmshddm VERSION ${GMSHDDM_MAJOR_VERSION}.${GMSHDDM_MINOR_VERSION}.${GMSHDDM_PATCH_VERSION} SOVERSION ${GMSHDDM_MAJOR_VERSION}.${GMSHDDM_MINOR_VERSION})
if(WIN32)
  set_target_properties(shared PROPERTIES PREFIX "" IMPORT_PREFIX ""
    IMPORT_SUFFIX ".lib" COMPILE_FLAGS "-DGMSHDDM_DLL -DGMSHDDM_DLL_EXPORT")
endif()
target_link_libraries(shared ${EXTRA_LIBS})

# Windows specific linker options
if(WIN32 AND NOT MSVC)
  set_target_properties(shared PROPERTIES LINK_FLAGS "-static -Wl,-allow-multiple-definition")
endif()

install(TARGETS shared DESTINATION ${GMSHDDM_LIB})
install(FILES ${HEADERS} DESTINATION ${GMSHDDM_INC})

# binary

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp)
  add_executable(gmshddm ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp)
  target_link_libraries(gmshddm shared)
endif()
