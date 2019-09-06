set(SRC
  FormulationDDM.cpp
)

file(GLOB HDR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.h)
append_gmshddm_src(problem "${SRC};${HDR}")
