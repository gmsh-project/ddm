set(SRC
  DDMField.cpp
  DDMFieldInterface.cpp
  DDMFieldOperator.cpp
  DDMInterfaceField.cpp
)

file(GLOB HDR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.h)
append_gmshddm_src(Fields "${SRC};${HDR}")
