set(SRC
)

file(GLOB HDR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.h)
append_gmshddm_src(function/executionTree "${SRC};${HDR}")
