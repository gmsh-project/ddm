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

# Locate MAGMA the same way the project's CMakeLists does: $MAGMA_DIR / $MAGMA_HOME,
# else /usr/local. Test 7 (MAGMA vbatched on managed memory) is the one that
# unblocks the staging refactor, so it is worth having.
MAGMA_FLAGS=""
for root in "$MAGMA_DIR" "$MAGMA_HOME" ~/local /usr/local /opt/magma; do
  [ -n "$root" ] || continue
  if [ -f "$root/include/magma_v2.h" ]; then
    MAGMA_FLAGS="-DPROBE_MAGMA -I$root/include -L$root/lib -lmagma"
    MAGMA_LIBDIR="$root/lib"
    echo "MAGMA found in $root -- Test 7 enabled"
    break
  fi
done
[ -n "$MAGMA_FLAGS" ] || echo "MAGMA not found (set MAGMA_DIR) -- Test 7 will be skipped"

case "$BACKEND" in
  hip)
    # --offload-arch=gfx942 is MI300A/MI300X. Add others if you target more.
    [ -n "$MAGMA_LIBDIR" ] && MAGMA_FLAGS="$MAGMA_FLAGS -Wl,-rpath,$MAGMA_LIBDIR"
    hipcc -O2 -std=c++17 -DPROBE_HIP --offload-arch=gfx942 -o memprobe memprobe.cpp $MAGMA_FLAGS
    ;;
  cuda)
    [ -n "$MAGMA_LIBDIR" ] && MAGMA_FLAGS="$MAGMA_FLAGS -Xlinker -rpath -Xlinker $MAGMA_LIBDIR"
    nvcc -O2 -std=c++17 -x cu -DPROBE_CUDA -o memprobe memprobe.cpp -lstdc++ $MAGMA_FLAGS
    ;;
  *)
    echo "Unknown BACKEND=$BACKEND (use hip or cuda)" >&2; exit 1
    ;;
esac

echo "built ./memprobe  (backend: $BACKEND)"

# memcg_gpu_probe: HIP-only, no MAGMA. Does cgroup memory.current track GPU-side
# allocations the way it tracks CPU memory? Only built when hipcc is the backend.
if [ "$BACKEND" = hip ]; then
  hipcc -O2 -std=c++17 --offload-arch=gfx942 -o memcg_gpu_probe memcg_gpu_probe.cpp
  echo "built ./memcg_gpu_probe"
fi

echo
echo "Run them under each configuration you care about:"
echo "  ./memprobe 8"
echo "  HSA_XNACK=1 ./memprobe 8"
echo "  HSA_XNACK=0 ./memprobe 8"
echo "  HSA_XNACK=1 ./memcg_gpu_probe 8"
echo "  HSA_XNACK=0 ./memcg_gpu_probe 8"
