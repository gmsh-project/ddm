# ddm

## MI300A (Lucia, partition apu)
- Busy CPU threads throttle the GPU: with `OMP_NUM_THREADS=24` the MAGMA batched kernels ran ~25x slower (~0.25 vs ~6.5 TFLOP/s complex-single getrf) than with 1 thread. `tools/magmabench/getrf_bench` measures MAGMA alone for comparison.
- XNACK does not change kernel speed. Without `HSA_XNACK=1`, `schurDeviceIsUnified()` is false and MagmaSchurBackend budgets VRAM and host RAM as two pools on the same HBM (OOM with >1 rank); `GMSHDDM_SCHUR_UNIFIED=1` forces the unified path either way.
- SLURM puts `memory.max` on the job/step cgroup, shared by every rank on the node; the per-task `memory.current` only sees one rank.
- Partition has `DefCpuPerGPU=24`: `--cpus-per-task` in the header makes `srun` fail (mutually exclusive with the injected cpus-per-gpu). Drop it and use `SLURM_CPUS_ON_NODE / SLURM_NTASKS_PER_NODE` for `OMP_NUM_THREADS`.
