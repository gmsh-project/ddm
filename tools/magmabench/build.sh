#!/bin/sh
# Build getrf_bench against the MAGMA ddm links to: MAGMA_DIR=/path/to/magma ./build.sh
set -e
cd "$(dirname "$0")"
: "${MAGMA_DIR:?set MAGMA_DIR to the MAGMA install ddm uses}"
hipcc -O2 -std=c++17 --offload-arch=gfx942 -o getrf_bench getrf_bench.cpp \
  -I"$MAGMA_DIR/include" -L"$MAGMA_DIR/lib" -lmagma -Wl,-rpath,"$MAGMA_DIR/lib"
echo "built ./getrf_bench"
