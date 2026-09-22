# memprobe

Standalone diagnostic: **do `hipMemGetInfo()` and `/proc/meminfo` describe the same
physical memory?**

`MagmaSchurBackend`'s adaptive batch planner sizes two budgets from two probes it
assumes are independent pools:

| budget | source | default fraction | code |
|---|---|---|---|
| per-batch VRAM working set | `hipMemGetInfo` | `GMSHDDM_SCHUR_VRAM_FRACTION` = 0.70 | `MagmaSchurBackend.cpp:1461` |
| host staging (`_h_Schur`) | `/proc/meminfo` or SLURM | `GMSHDDM_SCHUR_HOST_FRACTION` = 0.50 | `MagmaSchurBackend.cpp:1478` |

On a discrete GPU that is correct. On a unified-memory APU (MI300A) both describe
the same HBM, so the planner commits ~120% of one pool and fails late — inside a
MAGMA kernel or at the `calloc` of `_h_Schur`, after the split is already chosen.

Run this before changing any of that logic. It measures rather than assumes.

## Build & run

```sh
MAGMA_DIR=/path/to/magma ./build.sh   # picks hipcc if HIP headers resolve, else nvcc
./memprobe 8                          # 8 GiB test allocation (default)
```

`MAGMA_DIR` (or `MAGMA_HOME`, or MAGMA under `/usr/local`) enables Test 7. Without
it everything else still runs and Test 7 reports itself skipped.

Pick a size comfortably larger than driver noise but well within free memory.

## What it does

1. Prints the device attributes that identify an APU (`integrated`,
   `pageableMemoryAccess`, `directManagedMemAccessFromHost`), the NUMA topology
   (how many domains, which one the GPU sits in, which one this rank runs on),
   and every env var the planner reads.
2. Snapshots `hipMemGetInfo` free/total, `MemTotal`/`MemFree`/`MemAvailable`,
   `VmRSS`/`VmHWM`, and **per-NUMA-node `MemFree`**.
3. **Tests 1–4** allocate N GiB four ways — `hipMalloc`, `malloc`,
   `hipHostMalloc`, `hipMallocManaged` — faulting the pages in each time, and
   report which counters moved. **A counter that moves is a counter watching
   that pool.** Per-NUMA rows are printed for the GPU's own domain and for any
   other domain that reacted.
4. **Tests 5, 6, 8** launch a kernel that increments a buffer the CPU wrote,
   over managed, pinned and pageable memory, then read the result back on the
   CPU. Whichever allocators pass can carry a buffer both sides touch — that is
   what makes the staging copies removable.
5. **Test 7** runs a real `magma_zgetrf_nopiv_vbatched` with the matrices, the
   pointer array and the size arrays all in managed memory, and checks the
   factorisation exactly (builds `A = L·U` from known factors and requires MAGMA
   to hand `L` and `U` back). This is the test that unblocks the refactor, and it
   needs MAGMA — set `MAGMA_DIR` before `./build.sh`.
6. Prints a summary naming the consequence for the budgeting code.

## The per-NUMA detail

The topology section shows exactly how `MagmaSchurBackend::numaAvailBytes()`
turns one NUMA node into a budget, with both candidate formulas side by side:

```
  How MagmaSchurBackend sizes its budget from node0:
    MemFree                   22.49 GiB   (counted in full)
    Active(file)               7.54 GiB   (half counted)
    Inactive(file)            12.33 GiB   (half counted)
    SReclaimable               0.84 GiB   (half counted)
    = avail(kernel)           32.85 GiB   <== numaAvailBytes() uses this
      avail(inactive-only)    35.67 GiB   (the first version)
    GPUActive                  1.63 GiB   <== kernel GPU accounting
    GPUReclaim                 0.36 GiB
```

`avail(inactive-only)` is the formula the backend used first. It counts
`Inactive(file)` in full and ignores `Active(file)` entirely, so it collapses on a
node whose page cache is hot — it read 14.9 GiB of a 124.7 GiB Lucia node. The two
figures are printed together so the node itself settles which is right: if they
diverge sharply, the cache is lopsided and the kernel heuristic is the safer one.

Every allocation test then repeats those fields as deltas for the GPU's own node,
which is what shows whether a given allocator lands in that node's memory at all.

**`GPUActive` / `GPUReclaim`** are per-node GPU accounting exported by newer
kernels (absent ones are reported as such). They matter because if `GPUActive`
moves with a `hipMalloc`, it is a *direct* measurement of device memory on that
node — better than inferring from `MemFree`, and it would also capture the
`hipMalloc` that never reaches `VmRSS`. The summary says whether it tracked
`hipMalloc` and `hipMallocManaged`; on a discrete GPU it correctly reports "no",
since VRAM there is not system memory.

Pages are touched through a `volatile` pointer with an observable side effect.
A plain `memset` on a buffer that is then freed unread is dead-store-eliminated
at `-O2`, which silently reports a false "blind".

## Reading the output

- **Test 1, `MemAvailable` TRACKS** → shared pool. The two fractions double-count.
- **Test 2, `GPU free` blind while host counters TRACK** → the asymmetry that
  matters. `hipMemGetInfo` is an *allocator ledger* ("total minus what HIP handed
  out"), not a reading of free memory: it never notices host consumption of the
  same HBM. The VRAM budget then overcommits silently, and
  `getUsedGPUMemBytes()` (`MagmaSchurBackend.cpp:60`) under-reports the peak.
- **Test 7 succeeds** → MAGMA works on memory both sides touch, so `_h_Schur`
  duplicates `_d_A` in the same HBM for nothing; the copies at
  `MagmaSchurBackend.cpp:2685` and `:2754` can go.
- **Test 5 succeeds but Test 8 does not** → use `hipMallocManaged`, *not* XNACK.
  Same outcome without a MAGMA rebuild for `xnack+` or page-fault overhead.
- **Test 8 kills the process** with a memory access fault → that *is* the result:
  pageable host memory is not GPU-addressable here. It runs last for exactly this
  reason, so everything above it is already printed.
- **More NUMA nodes than one** → `/proc/meminfo` spans the whole machine while
  `hipMemGetInfo` covers one device. `/sys/devices/system/node/nodeN/meminfo` is
  the probe that matches a single GPU's memory.

## Running under MPI

Each rank picks its device from `SLURM_LOCALID` / `OMPI_COMM_WORLD_LOCAL_RANK`
(override with a second argument: `./memprobe 8 2`). **Check the banner: every
rank must report a different device number.** If several ranks land on one
device they see each other's allocations through `hipMemGetInfo` and every
delta is meaningless — the giveaway is baselines that step down by exactly the
test size from rank to rank.

Under MPI each rank writes to `memprobe.rank<N>.dev<D>.txt` instead of stdout —
four ranks on one stream interleave mid-line and the log becomes unreadable. Set
`MEMPROBE_STDOUT=1` to keep everything on stdout anyway.

Even with one rank per device, concurrent ranks perturb `/proc/meminfo`, which is
machine-wide: with four ranks each allocating 8 GiB you will see `MemAvailable`
drop by ~32 GiB, not 8. That is not noise — it is the point. The per-NUMA row for
the GPU's own node stays accurate to a few percent, which is exactly why the
planner should read that instead.

## Run it more than once

The answers depend on configuration, so sweep what you intend to use:

```sh
HSA_XNACK=1 ./memprobe 8
HSA_XNACK=0 ./memprobe 8
```

and repeat under each memory partitioning (NPS1/NPS4) and compute partitioning
(SPX/CPX) mode.

Also run it under `srun` with your real job's flags, at your real rank count. The
planner prefers `SLURM_MEM_PER_*` over `/proc/meminfo`
(`MagmaSchurBackend.cpp:1341-1360`), and those are node-wide numbers divided by
rank count — on a multi-APU node the per-NUMA rows are what tell you whether that
division lands anywhere near one device's share. If the summary warns that the
rank and the GPU are on different NUMA domains, bind the rank and rerun; first
touch would otherwise place the staging arrays in the wrong memory.

---

# memcg_gpu_probe

A second, narrower probe, for one question the removal of the NUMA path raised:
**does cgroup v2 `memory.current` charge GPU-side allocations to your job the same
way it charges ordinary CPU memory?** If it does, then

```
Available = Total_budget - memory.current
```

is a single authoritative counter and the planner needs neither `hipMemGetInfo`
nor `/proc/meminfo` nor an application-side staging counter on the unified path.

It allocates `size_mb` (default 2048) six ways and prints, against the allocation
size, the delta in `memory.current`, in `hipMemGetInfo` used, and in `VmRSS`, plus
the same after `free()`:

| # | allocation | first touch | question it answers |
|---|---|---|---|
| 1 | `malloc` | CPU (`memset`) | reference — must move `memory.current` |
| 2 | `malloc` | GPU kernel (HMM) | does a demand-faulted page get charged? (skipped if `pageableMemoryAccess=0`) |
| 3 | `hipMalloc` | GPU kernel | **the decisive one** — device BOs are what `magma_malloc` / `_d_A` / `_d_Schur` are |
| 4 | `hipHostMalloc` | GPU kernel | coherent/pinned host |
| 5 | `hipMallocManaged` | GPU kernel | lazily migrated |
| 6 | `hipMallocManaged` | `hipMemPrefetchAsync` | eager commit |

The banner also reports the cgroup path, `memory.max` / `.peak`, the `anon` vs
`file` (reclaimable cache) split of `memory.stat`, and the process count in the
cgroup — which says whether `memory.current` is per-rank (scale `Total_budget`
down) or already aggregates the job.

```sh
./build.sh                       # builds memcg_gpu_probe alongside memprobe (hipcc only)
HSA_XNACK=1 ./memcg_gpu_probe 8
HSA_XNACK=0 ./memcg_gpu_probe 8
```

**If test 3 moves `memory.current` by ~8 GiB, the formula is sound.** If it does
not, `memory.current` misses device BOs and you still have to track them yourself.
