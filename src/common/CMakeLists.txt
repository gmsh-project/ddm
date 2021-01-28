set(SRC
  GmshDdm.cpp
  MPIInterface.cpp
  Options.cpp
)

file(GLOB HDR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.h)
append_gmshddm_src(common "${SRC};${HDR}")
