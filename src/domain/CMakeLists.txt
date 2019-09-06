set(SRC
  VolumeDomain.cpp
  InterfaceDomain.cpp
)

file(GLOB HDR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.h)
append_gmshddm_src(domain "${SRC};${HDR}")
