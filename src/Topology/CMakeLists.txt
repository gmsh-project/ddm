set(SRC
  DDMDomain.cpp
  DDMInterfaceDomain.cpp
  Graph.cpp
  Interface.cpp
  Subdomain.cpp
)

file(GLOB HDR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.h)
append_gmshddm_src(Topology "${SRC};${HDR}")
