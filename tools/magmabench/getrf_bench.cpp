// Isolates the MagmaSchurBackend luA phase: complex-float getrf_nopiv on a batch of
// ~n-sized matrices, varying one factor at a time (fixed vs variable-size API, packed
// lda = n as ddm does vs lda rounded up to 32 as MAGMA's testers do).
//
//   ./getrf_bench [n=1600] [batch=700] [spread=150]
//   HSA_XNACK=0 ./getrf_bench ; HSA_XNACK=1 ./getrf_bench
#include <magma_v2.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static double now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv)
{
  const int n      = argc > 1 ? std::atoi(argv[1]) : 1600;
  const int batch  = argc > 2 ? std::atoi(argv[2]) : 700;
  const int spread = argc > 3 ? std::atoi(argv[3]) : 150;

  magma_init();
  magma_queue_t q;
  magma_queue_create(0, &q);

  hipDeviceProp_t prop;
  hipGetDeviceProperties(&prop, 0);
  const char *xn = std::getenv("HSA_XNACK");
  std::printf("device %s (%s), HSA_XNACK=%s, n=%d batch=%d spread=+-%d\n",
              prop.name, prop.gcnArchName, xn ? xn : "(unset)", n, batch, spread);

  // Sizes: all n, or uniform in [n-spread, n+spread] like ddm's subdomains.
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> dist(n - spread, n + spread);
  std::vector<magma_int_t> fixedN(batch + 1, n), varN(batch + 1);
  for (int i = 0; i < batch; i++) varN[i] = dist(rng);
  varN[batch] = 0;

  // One buffer big enough for every variant.
  const int nmax = n + spread;
  const size_t maxElems = (size_t)batch * (size_t)magma_roundup(nmax, 32) * (size_t)nmax;
  magmaFloatComplex *dA;
  if (magma_cmalloc(&dA, maxElems) != MAGMA_SUCCESS) {
    std::printf("cannot allocate %.2f GB on device\n", maxElems * 8.0 / 1e9);
    return 1;
  }
  magmaFloatComplex **dPtr;
  magma_int_t *dM, *dLd, *dInfo;
  magma_malloc((void **)&dPtr, batch * sizeof(magmaFloatComplex *));
  magma_imalloc(&dM, batch + 1);
  magma_imalloc(&dLd, batch + 1);
  magma_imalloc(&dInfo, batch + 1);

  struct Case { const char *name; bool variable; bool aligned; bool varSizes; };
  const Case cases[] = {
    {"batched  fixed n , ld=n       ", false, false, false},
    {"batched  fixed n , ld=round32 ", false, true,  false},
    {"vbatched fixed n , ld=n       ", true,  false, false},
    {"vbatched var n   , ld=n packed", true,  false, true },  // what ddm does
    {"vbatched var n   , ld=round32 ", true,  true,  true },
  };

  for (const Case &c : cases) {
    const std::vector<magma_int_t> &sz = c.varSizes ? varN : fixedN;
    std::vector<magma_int_t> ld(batch + 1, 1);
    std::vector<magmaFloatComplex *> ptr(batch);
    size_t off = 0;
    double flops = 0;
    for (int i = 0; i < batch; i++) {
      ld[i] = c.aligned ? magma_roundup(sz[i], 32) : sz[i];
      ptr[i] = dA + off;
      off += (size_t)ld[i] * sz[i];
      flops += 8.0 / 3.0 * (double)sz[i] * sz[i] * sz[i];
    }
    magma_setvector(batch, sizeof(magmaFloatComplex *), ptr.data(), 1, dPtr, 1, q);
    magma_setvector(batch + 1, sizeof(magma_int_t), sz.data(), 1, dM, 1, q);
    magma_setvector(batch + 1, sizeof(magma_int_t), ld.data(), 1, dLd, 1, q);

    double best = 1e30;
    for (int rep = 0; rep < 3; rep++) {
      // Diagonally dominant so the no-pivot LU is stable; refilled since getrf is in place.
      for (int i = 0; i < batch; i++)
        magmablas_claset(MagmaFull, sz[i], sz[i], MAGMA_C_MAKE(1.f, 0.f),
                         MAGMA_C_MAKE(2.f * sz[i], 0.f), ptr[i], ld[i], q);
      magma_queue_sync(q);
      const double t0 = now();
      if (c.variable)
        magma_cgetrf_nopiv_vbatched(dM, dM, dPtr, dLd, dInfo, batch, q);
      else
        magma_cgetrf_nopiv_batched(n, n, dPtr, ld[0], dInfo, batch, q);
      magma_queue_sync(q);
      best = std::min(best, now() - t0);
    }
    std::printf("%s : %8.3f s  %7.2f TFLOP/s\n", c.name, best, flops * 1e-12 / best);
  }

  magma_free(dA);
  magma_free(dPtr);
  magma_free(dM);
  magma_free(dLd);
  magma_free(dInfo);
  magma_queue_destroy(q);
  magma_finalize();
  return 0;
}
