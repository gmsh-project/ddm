set(EXAMPLES
  helmholtz/checkerboard_bcgs
  helmholtz/crossPoints
  helmholtz/scattering/planeWaveDisk
  helmholtzflow/freefield
  helmholtzflow/waveguide
  maxwell/waveguide
  maxwell/weak_FEM_BEM_coupling
  navier/crossPoints
  navier/scattering
)

foreach(EXAMPLE ${EXAMPLES})
  add_test(NAME "example:${EXAMPLE}:mkdir" COMMAND "${CMAKE_COMMAND}" -E make_directory build WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE})
  add_test(NAME "example:${EXAMPLE}:cmake" COMMAND "${CMAKE_COMMAND}" -DCMAKE_PREFIX_PATH=${CMAKE_INSTALL_PREFIX} .. WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE}/build)
  add_test(NAME "example:${EXAMPLE}:build" COMMAND "${CMAKE_MAKE_PROGRAM}" WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE}/build)
endforeach()
