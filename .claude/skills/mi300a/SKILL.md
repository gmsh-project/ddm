---
name: mi300a
description: Runs gmshddm sur MI300A (partition apu de Lucia, ROCm/HIP, mémoire unifiée) - threads CPU qui brident le GPU, XNACK, cgroups mémoire, options slurm de la partition. À utiliser pour tout run ou débogage sur apu/MI300A.
---

# MI300A (Lucia, partition apu)
- Des threads CPU occupés brident le GPU : avec `OMP_NUM_THREADS=24`, les noyaux MAGMA batchés tournent ~25x moins vite (~0.25 contre ~6.5 TFLOP/s de getrf complexe simple) qu'avec 1 thread. `tools/magmabench/getrf_bench` mesure MAGMA seul.
- XNACK ne change pas la vitesse des noyaux. Sans `HSA_XNACK=1`, `schurDeviceIsUnified()` est faux et MagmaSchurBackend budgète VRAM et RAM hôte comme deux réserves sur la même HBM (OOM à plus d'un rang) ; `GMSHDDM_SCHUR_UNIFIED=1` force le chemin unifié.
- Slurm met `memory.max` sur le cgroup du job/step, partagé par tous les rangs du nœud ; le `memory.current` par tâche ne voit qu'un rang.
- La partition a `DefCpuPerGPU=24` : `--cpus-per-task` dans l'en-tête fait échouer `srun` (exclusif avec le cpus-per-gpu injecté). Le retirer et prendre `SLURM_CPUS_ON_NODE / SLURM_NTASKS_PER_NODE` pour `OMP_NUM_THREADS`.
