#!/bin/sh
# Build memprobe. Prefers hipcc (the MI300A target); falls back to nvcc so the
# probe can be smoke-tested on a CUDA dev box. Override with BACKEND=hip|cuda.
set -e
cd "$(dirname "$0")"

BACKEND="${BACKEND:-auto}"

# Auto-detect. hipcc can be installed without the HIP headers (common on a CUDA
# dev box), so check that <hip/hip_runtime.h> actually resolves before choosing it.
if [ "$BACKEND" = "auto" ]; then
  if command -v hipcc >/dev/null 2>&1 && \
     echo '#include <hip/hip_runtime.h>' | hipcc -x hip -fsyntax-only - >/dev/null 2>&1; then
    BACKEND=hip
  elif command -v nvcc >/dev/null 2>&1; then
    BACKEND=cuda
  else
    echo "Neither a working hipcc nor nvcc found." >&2; exit 1
  fi
fi

case "$BACKEND" in
  hip)
    # --offload-arch=gfx942 is MI300A/MI300X. Add others if you target more.
    hipcc -O2 -std=c++17 -DPROBE_HIP --offload-arch=gfx942 -o memprobe memprobe.cpp
    ;;
  cuda)
    nvcc -O2 -std=c++17 -x cu -DPROBE_CUDA -o memprobe memprobe.cpp -lstdc++
    ;;
  *)
    echo "Unknown BACKEND=$BACKEND (use hip or cuda)" >&2; exit 1
    ;;
esac

echo "built ./memprobe  (backend: $BACKEND)"
echo
echo "Run it under each configuration you care about:"
echo "  ./memprobe 8"
echo "  HSA_XNACK=1 ./memprobe 8"
echo "  HSA_XNACK=0 ./memprobe 8"
