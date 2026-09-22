// memcg_gpu_probe.cpp
//
// Purpose
// -------
// Decide whether  Available = Total_budget - memory.current  is a sound way to
// track "how much can I still allocate" on an MI300A APU, i.e. whether the
// cgroup v2 counter memory.current charges GPU-side allocations the same way it
// charges ordinary CPU-touched memory:
//
//   * plain malloc, CPU-touched            (reference: must be charged)
//   * plain malloc, GPU-touched under XNACK (HMM first-touch fault)
//   * hipMalloc  + GPU-touched             (device BO -- the Schur backend's workhorse)
//   * hipHostMalloc + GPU-touched          (coherent/pinned host)
//   * hipMallocManaged + GPU-touched       (lazy migrate)
//   * hipMallocManaged + hipMemPrefetchAsync(dev)   (eager commit)
//
// For each case it prints, against the allocation size:
//   Δmemory.current   -> did the cgroup charge it to your job?
//   Δhip_used         -> did the driver register a mapping? (hipMemGetInfo)
//   ΔVmRSS            -> did it land in this process's CPU page tables?
// and the same three after free(), so you can see whether accounting is prompt.
//
// If memory.current moves by ~alloc size for hipMalloc AND for the GPU-touched
// cases, then a single poll of memory.current replaces the hipMemGetInfo + /proc
// juggling and no application-side staging counter is needed.
//
// Build:  ./build.sh          (or: hipcc -O2 -std=c++17 --offload-arch=gfx942 \
//                                    -o memcg_gpu_probe memcg_gpu_probe.cpp)
// Run:    HSA_XNACK=1 ./memcg_gpu_probe [size_mb]     (default 2048)
//         HSA_XNACK=0 ./memcg_gpu_probe [size_mb]     (malloc+GPU test self-skips)

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <fstream>
#include <vector>

#define HIP_CHECK(cmd) do {                                                   \
    hipError_t _e = (cmd);                                                    \
    if (_e != hipSuccess) {                                                   \
      std::fprintf(stderr, "HIP error '%s' at %s:%d\n",                       \
                   hipGetErrorString(_e), __FILE__, __LINE__);                \
      std::exit(1);                                                           \
    }                                                                        \
  } while (0)

// Soft check: warn and return false instead of aborting, so an unsupported
// allocator (old ROCm, managed disabled, ...) just skips its test.
static bool hipSoft(hipError_t e, const char *what) {
  if (e != hipSuccess)
    std::fprintf(stderr, "  (skipped) %s -> %s\n", what, hipGetErrorString(e));
  return e == hipSuccess;
}

// --------------------------------------------------------------------------
// cgroup readers (v2 preferred, v1 fallback)
// --------------------------------------------------------------------------

static std::string cgroupV2Rel() {
  std::ifstream f("/proc/self/cgroup");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("0::", 0) == 0) return line.substr(3);
  return "";
}

static std::string cgroupV1MemRel() {
  std::ifstream f("/proc/self/cgroup");
  std::string line;
  while (std::getline(f, line)) {
    const size_t c1 = line.find(':');
    if (c1 == std::string::npos) continue;
    const size_t c2 = line.find(':', c1 + 1);
    if (c2 == std::string::npos) continue;
    if (line.substr(c1 + 1, c2 - c1 - 1).find("memory") != std::string::npos)
      return line.substr(c2 + 1);
  }
  return "";
}

static long long readLL(const std::string &path) {
  std::ifstream f(path);
  if (!f.good()) return -2;                 // not present
  std::string v;
  std::getline(f, v);
  if (v == "max") return -1;                // unlimited
  try { return std::stoll(v); } catch (...) { return -2; }
}

// Try v2 (nested then root), then v1 (nested then root). Records the path used.
static long long readCgroup(const char *v2name, const char *v1name,
                            std::string *usedPath = nullptr) {
  std::vector<std::string> cand;
  const std::string rel2 = cgroupV2Rel();
  if (!rel2.empty()) cand.push_back("/sys/fs/cgroup" + rel2 + "/" + v2name);
  cand.push_back(std::string("/sys/fs/cgroup/") + v2name);
  if (v1name) {
    const std::string rel1 = cgroupV1MemRel();
    if (!rel1.empty()) cand.push_back("/sys/fs/cgroup/memory" + rel1 + "/" + v1name);
    cand.push_back(std::string("/sys/fs/cgroup/memory/") + v1name);
  }
  for (const auto &p : cand) {
    const long long v = readLL(p);
    if (v != -2) { if (usedPath) *usedPath = p; return v; }
  }
  return -2;
}

static long long readMemCurrent() { return readCgroup("memory.current", "memory.usage_in_bytes"); }
static long long readMemMax()     { return readCgroup("memory.max",     "memory.limit_in_bytes"); }
static long long readMemPeak()    { return readCgroup("memory.peak",    "memory.max_usage_in_bytes"); }

static long long readMemStat(const char *v2key, const char *v1key) {
  std::vector<std::string> cand;
  const std::string rel2 = cgroupV2Rel();
  if (!rel2.empty()) cand.push_back("/sys/fs/cgroup" + rel2 + "/memory.stat");
  cand.push_back("/sys/fs/cgroup/memory.stat");
  const std::string rel1 = cgroupV1MemRel();
  if (!rel1.empty()) cand.push_back("/sys/fs/cgroup/memory" + rel1 + "/memory.stat");
  cand.push_back("/sys/fs/cgroup/memory/memory.stat");
  for (const auto &p : cand) {
    std::ifstream f(p);
    if (!f.good()) continue;
    std::string k; long long val;
    while (f >> k >> val) {
      if (v2key && k == v2key) return val;
      if (v1key && k == v1key) return val;
    }
  }
  return -2;
}

static long long readRssBytes() {
  std::ifstream f("/proc/self/status");
  std::string k;
  while (f >> k) {
    if (k == "VmRSS:") { long long v; f >> v; return v * 1024; }
    std::string rest; std::getline(f, rest);
  }
  return -2;
}

// --------------------------------------------------------------------------
// formatting
// --------------------------------------------------------------------------

static double MiB(long long b)  { return (double)b / (1024.0 * 1024.0); }
static double MiBu(size_t b)    { return (double)b / (1024.0 * 1024.0); }

static std::string mibStr(long long b, const char *na = "N/A") {
  if (b == -2) return na;
  if (b == -1) return "unlimited";
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.1f MiB", MiB(b));
  return buf;
}

// --------------------------------------------------------------------------
// snapshot of every "used memory" counter we care about
// --------------------------------------------------------------------------

struct Snap {
  long long cur;        // cgroup memory.current
  long long rss;        // /proc/self/status VmRSS
  size_t    hipFree;
  size_t    hipTotal;
  long long hipUsed() const { return (long long)hipTotal - (long long)hipFree; }
};

static Snap takeSnap() {
  Snap s;
  s.cur = readMemCurrent();
  s.rss = readRssBytes();
  HIP_CHECK(hipMemGetInfo(&s.hipFree, &s.hipTotal));
  return s;
}

static void reportDelta(const char *label, const Snap &a, const Snap &b) {
  const long long dCur = (a.cur >= 0 && b.cur >= 0) ? b.cur - a.cur : 0;
  const long long dRss = (a.rss >= 0 && b.rss >= 0) ? b.rss - a.rss : 0;
  const long long dHip = b.hipUsed() - a.hipUsed();
  std::printf("    %-30s  Δmem.current %+9.1f   Δhip_used %+9.1f   ΔVmRSS %+9.1f   (MiB)\n",
              label, MiB(dCur), MiB(dHip), MiB(dRss));
}

// --------------------------------------------------------------------------
// GPU first-touch: grid-stride so any size fits a fixed launch config
// --------------------------------------------------------------------------

__global__ void touchKernel(float *p, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    p[i] = 1.0f;
}

static volatile char g_sink;  // defeats dead-store elimination on CPU touch

enum Kind { K_MALLOC, K_HIPMALLOC, K_HIPHOST, K_MANAGED };

static void runTest(const char *name, Kind kind, size_t bytes, size_t nFloats,
                    bool cpuTouch, bool gpuTouch, bool prefetch, int dev) {
  std::printf("\n=== %s (%.0f MiB) ===\n", name, MiBu(bytes));

  const Snap s0 = takeSnap();

  void *p = nullptr;
  switch (kind) {
    case K_MALLOC:    p = std::malloc(bytes); break;
    case K_HIPMALLOC: if (!hipSoft(hipMalloc(&p, bytes), "hipMalloc")) return; break;
    case K_HIPHOST:   if (!hipSoft(hipHostMalloc(&p, bytes, hipHostMallocDefault), "hipHostMalloc")) return; break;
    case K_MANAGED:   if (!hipSoft(hipMallocManaged(&p, bytes, hipMemAttachGlobal), "hipMallocManaged")) return; break;
  }
  if (!p) { std::printf("    allocation returned null\n"); return; }

  Snap s1 = takeSnap();
  reportDelta("after allocate (untouched)", s0, s1);

  if (cpuTouch) {
    std::memset(p, 1, bytes);
    g_sink = ((char *)p)[bytes - 1];         // observable read -> memset is live
    const Snap s2 = takeSnap();
    reportDelta("after CPU touch (memset)", s1, s2);
    s1 = s2;
  }

  if (prefetch && kind == K_MANAGED) {
    if (hipSoft(hipMemPrefetchAsync(p, bytes, dev), "hipMemPrefetchAsync")) {
      HIP_CHECK(hipDeviceSynchronize());
      const Snap s2 = takeSnap();
      reportDelta("after prefetch -> device", s1, s2);
      s1 = s2;
    }
  }

  if (gpuTouch) {
    touchKernel<<<dim3(512), dim3(256)>>>((float *)p, nFloats);
    const hipError_t launch = hipGetLastError();
    if (launch != hipSuccess) {
      std::fprintf(stderr, "    kernel launch failed: %s (XNACK off / pageable unsupported?)\n",
                   hipGetErrorString(launch));
    } else {
      const hipError_t run = hipDeviceSynchronize();
      if (run != hipSuccess)
        std::fprintf(stderr, "    kernel faulted: %s\n", hipGetErrorString(run));
      else {
        const Snap s2 = takeSnap();
        reportDelta("after GPU touch (kernel)", s1, s2);
        s1 = s2;
      }
    }
  }

  (void)hipGetLastError();  // clear any sticky state before the cleanup calls

  const Snap sb = takeSnap();
  switch (kind) {
    case K_MALLOC:    std::free(p); break;
    case K_HIPMALLOC: HIP_CHECK(hipFree(p)); break;
    case K_HIPHOST:   HIP_CHECK(hipHostFree(p)); break;
    case K_MANAGED:   HIP_CHECK(hipFree(p)); break;
  }
  const Snap sa = takeSnap();
  reportDelta("after free", sb, sa);
}

// --------------------------------------------------------------------------

static void deviceBanner(int dev) {
  hipDeviceProp_t pr;
  HIP_CHECK(hipGetDeviceProperties(&pr, dev));

  int integrated = 0, pageable = 0, pageableHPT = 0, managed = 0, concManaged = 0;
  hipDeviceGetAttribute(&integrated,  hipDeviceAttributeIntegrated, dev);
  hipDeviceGetAttribute(&pageable,    hipDeviceAttributePageableMemoryAccess, dev);
  hipDeviceGetAttribute(&pageableHPT, hipDeviceAttributePageableMemoryAccessUsesHostPageTables, dev);
  hipDeviceGetAttribute(&managed,     hipDeviceAttributeManagedMemory, dev);
  hipDeviceGetAttribute(&concManaged, hipDeviceAttributeConcurrentManagedAccess, dev);

  const std::string arch = pr.gcnArchName;
  const char *xn = arch.find("xnack+") != std::string::npos ? "xnack+ (on)"
                 : arch.find("xnack-") != std::string::npos ? "xnack- (off)"
                                                            : "unspecified (driver default)";

  std::printf("device %d : %s  [%s]\n", dev, pr.name, pr.gcnArchName);
  std::printf("  integrated ...................... %d   (1 = APU, shared physical memory)\n", integrated);
  std::printf("  pageableMemoryAccess ........... %d   (1 = malloc ptr works in kernels = XNACK effective)\n", pageable);
  std::printf("  ...UsesHostPageTables ......... %d\n", pageableHPT);
  std::printf("  managedMemory ................. %d\n", managed);
  std::printf("  concurrentManagedAccess ...... %d\n", concManaged);
  std::printf("  arch xnack suffix ............. %s\n", xn);
}

static void cgroupBanner() {
  std::string usedPath;
  const long long cur = readCgroup("memory.current", "memory.usage_in_bytes", &usedPath);
  const bool rootFallback =
      usedPath.rfind("/sys/fs/cgroup/memory.", 0) == 0 ||
      usedPath.rfind("/sys/fs/cgroup/memory/memory.", 0) == 0;

  std::printf("cgroup :\n");
  std::printf("  /proc/self/cgroup (v2) ........ %s\n",
              cgroupV2Rel().empty() ? "(none - system is cgroup v1)" : cgroupV2Rel().c_str());
  std::printf("  resolved counter file ........ %s\n", usedPath.empty() ? "N/A" : usedPath.c_str());
  if (rootFallback)
    std::printf("  ** WARNING: using the ROOT cgroup - numbers are system-wide, not your job **\n");
  std::printf("  memory.current ............... %s\n", mibStr(cur).c_str());
  std::printf("  memory.max .................. %s\n", mibStr(readMemMax()).c_str());
  std::printf("  memory.peak ................. %s\n", mibStr(readMemPeak()).c_str());
  std::printf("  memory.stat anon ............ %s\n", mibStr(readMemStat("anon", "total_rss")).c_str());
  std::printf("  memory.stat file (cache) ... %s   <- reclaimable; inflates memory.current\n",
              mibStr(readMemStat("file", "total_cache")).c_str());

  const std::string rel = cgroupV2Rel();
  if (!rel.empty()) {
    std::ifstream f("/sys/fs/cgroup" + rel + "/cgroup.procs");
    int n = 0; std::string l;
    while (std::getline(f, l)) n++;
    std::printf("  processes in this cgroup .... %d   (1-few => per-task cgroup, scale Total_budget per rank;\n", n);
    std::printf("  %s many => shared job cgroup, memory.current already aggregates ranks)\n", "                                   ");
  }
}

int main(int argc, char **argv) {
  const size_t sizeMB  = (argc > 1) ? std::strtoull(argv[1], nullptr, 10) : 2048;
  const size_t bytes   = sizeMB * 1024ULL * 1024ULL;
  const size_t nFloats = bytes / sizeof(float);

  const int dev = 0;
  HIP_CHECK(hipSetDevice(dev));

  const char *xnack = std::getenv("HSA_XNACK");
  std::printf("HSA_XNACK = %s\n", xnack ? xnack : "(unset)");
  std::printf("allocation size = %zu MiB (%zu floats) per test\n\n", sizeMB, nFloats);

  deviceBanner(dev);
  std::printf("\n");
  cgroupBanner();

  int pageable = 0;
  hipDeviceGetAttribute(&pageable, hipDeviceAttributePageableMemoryAccess, dev);

  // 1. reference: ordinary CPU memory, must be charged to memory.current
  runTest("malloc + CPU touch", K_MALLOC, bytes, nFloats, true, false, false, dev);

  // 2. the case in question: malloc region first-touched by the GPU (HMM)
  if (pageable)
    runTest("malloc + GPU touch (HMM)", K_MALLOC, bytes, nFloats, false, true, false, dev);
  else
    std::printf("\n=== malloc + GPU touch (HMM) ===\n"
                "    SKIPPED: pageableMemoryAccess=0 (XNACK off) - a kernel cannot touch a malloc pointer\n");

  // 3. device BO - what magma_malloc / _d_A / _d_Schur actually are
  runTest("hipMalloc + GPU touch", K_HIPMALLOC, bytes, nFloats, false, true, false, dev);

  // 4. coherent / pinned host memory
  runTest("hipHostMalloc + GPU touch", K_HIPHOST, bytes, nFloats, false, true, false, dev);

  // 5. managed memory, lazily migrated by the GPU fault
  runTest("hipMallocManaged + GPU touch", K_MANAGED, bytes, nFloats, false, true, false, dev);

  // 6. managed memory forced resident on the device up front
  runTest("hipMallocManaged + prefetch(dev)", K_MANAGED, bytes, nFloats, false, false, true, dev);

  std::printf("\n----------------------------------------------------------------------\n");
  std::printf("How to read this:\n");
  std::printf(" * Δmem.current ~ alloc size  =>  cgroup charges that memory to your job.\n");
  std::printf("   If tests 2, 3 and 5 all do this, then\n");
  std::printf("       Available = Total_budget - memory.current\n");
  std::printf("   is sound and no application-side staging counter is needed.\n");
  std::printf("   If test 3 (hipMalloc) does NOT move mem.current, the counter misses device\n");
  std::printf("   BOs - the dominant consumer in the Schur backend - and the formula breaks.\n");
  std::printf(" * Δhip_used moves for hipMalloc always; for HMM/managed only once the pages are\n");
  std::printf("   mapped on the device; never for pure CPU-touched malloc.\n");
  std::printf(" * ΔVmRSS: HMM pages migrated to the device may leave the CPU page tables, so RSS\n");
  std::printf("   can rise on CPU touch and fall again on GPU touch.\n");
  std::printf(" * 'after free' ~ -alloc size => accounting is prompt. Near 0 => deferred/cached;\n");
  std::printf("   poll again shortly or the budget will lag reality.\n");
  return 0;
}
