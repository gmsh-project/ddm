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
./build.sh              # picks hipcc if HIP headers resolve, else nvcc
./memprobe 8            # 8 GiB test allocation (default)
```

Pick a size comfortably larger than driver noise but well within free memory.

## What it does

1. Prints the device attributes that identify an APU (`integrated`,
   `pageableMemoryAccess`) and every env var the planner reads.
2. Snapshots `hipMemGetInfo` free/total, `MemTotal`/`MemFree`/`MemAvailable`,
   and `VmRSS`/`VmHWM`.
3. Allocates N GiB four ways — `hipMalloc`, `malloc`, `hipHostMalloc`,
   `hipMallocManaged` — faulting the pages in each time, and reports which
   counters moved. **A counter that moves is a counter watching that pool.**
4. Launches a kernel dereferencing a plain `malloc`'d pointer. This decides
   whether the host↔device staging can be deleted outright.
5. Prints a summary naming the consequence for the budgeting code.

Pages are touched through a `volatile` pointer with an observable side effect.
A plain `memset` on a buffer that is then freed unread is dead-store-eliminated
at `-O2`, which silently reports a false "blind".

## Reading the output

- **Test 1, `MemAvailable` TRACKS** → shared pool. The two fractions double-count.
- **Test 2, `GPU free` TRACKS** → shared pool, seen from the other side.
- **Test 5 succeeds** → `_h_Schur` duplicates `_d_A` in the same HBM for nothing;
  the copies at `MagmaSchurBackend.cpp:2685` and `:2754` can go.
- **Test 5 kills the process** with a memory access fault → that *is* the result:
  pageable host memory is not GPU-addressable in this configuration. It runs last
  for exactly this reason, so everything else is already printed.

## Run it more than once

The answers depend on configuration, so sweep what you intend to use:

```sh
HSA_XNACK=1 ./memprobe 8
HSA_XNACK=0 ./memprobe 8
```

and repeat under each memory partitioning (NPS1/NPS4) and compute partitioning
(SPX/CPX) mode. Also run it under `srun` with your real job's flags — the planner
prefers `SLURM_MEM_PER_*` over `/proc/meminfo` (`MagmaSchurBackend.cpp:1341-1360`),
and those static budgets are node-wide numbers divided by rank count, which is a
separate thing worth confirming on a multi-APU node.
