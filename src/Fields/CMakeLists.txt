set(SRC
  DDMFieldInterface.cpp
  VolumeField.cpp
  InterfaceField.cpp
)

file(GLOB HDR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.h)
append_gmshddm_src(Fields "${SRC};${HDR}")
