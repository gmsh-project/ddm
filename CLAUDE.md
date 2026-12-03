# gmshddm

Skills du dépôt (`.claude/skills/`) : `gpu-backends` (internes Schur / cuDSS / Dn. LU / `gpugmres`, variables `GMSHDDM_*`, validation locale), `mi300a` (partition apu de Lucia).

## Build et tests
- gmshfem (dépendance) : `~/Source/fem/build` ; ddm : `~/Source/ddm/build` (`make -j 16`, CUDA + cuDSS). Les tutos linkent la lib installée : `sudo make install` pour qu'un tuto voie les changements. PETSc est en complexe **simple** précision (`arch-linux-c-opt-single`).
- Tester sans sudo : `cmake --install build --prefix <dir>` (l'erreur sur `install_manifest.txt` est sans conséquence), compiler une copie du tuto avec `-DGMSHDDM_LIB=<dir>/lib64/libgmshddm.so -DGMSHDDM_INC=<dir>/include`, lancer avec `LD_LIBRARY_PATH=<dir>/lib64:$LD_LIBRARY_PATH` et `-use_gpu_aware_mpi 0`.
- Cas rapides (3dCube, `tutorials/helmholtz/3dCube/build/quickCompile.sh`) : multi-RHS `-nDom 8 -lc 0.1 -order 2 -fullmesh 1 -ddm_ksp_max_it 60` avec 2 sources (cudss : 23 itérations en hpddm, 22 en `gpugmres`) ; Schur `-nDom 16 -lc 0.1 -order 1` (21 itérations pour cudss, magmaschur, magmaschurbatch). Les résidus varient vers le 7e chiffre d'un run à l'autre : relancer aussi la référence. Sous zsh, passer une variable d'options en `${=C}`. Solutions : `-saveSolution 1 -iopath <dir>`, comparer les `$NodeData` de `u_0.msh` (source s aux steps 2s et 2s+1).
- Build sans MAGMA : `cmake -S . -B <dir> -DENABLE_MAGMA=OFF -DENABLE_CUDSS=ON`. Tests PETSc CUDA : `PETSC_OPTIONS="-use_gpu_aware_mpi 0"`, filtrer avec `search='…'` ; jamais en parallèle d'un run du tuto (OOM).
- Chaque run du tuto écrit un `crustal_*.msh` de 1,5 GB dans le cwd : le supprimer si le cwd est sur tmpfs.
- Build sans GPU : `~/Source/cpuStack/stackenv-recent.sh` (PETSc 3.22 `--with-cuda=0`), avec un `fem` à jour dans un préfixe (copier `gmsh.h`). `PETSC_VERSION_LT` y est toujours faux.

## Pièges
- `-backend none` : MUMPS appelle le METIS 64 bits exporté par libgmsh (dès l'initialisation, `METIS_SETDEFAULTOPTIONS`, quel que soit ICNTL(7)) : SIGFPE, SEGV, tas corrompu. Environnement, pas DDM. Changer d'ordering (AMF, SCOTCH) ne protège pas ; seul `LD_PRELOAD` du `libmetis.so` 32 bits marche, en `-loadMesh`. Vrai correctif : libgmsh compilée avec `contrib/metis` en `-fvisibility=hidden` (`gmsh/CMakeLists.txt`) ; vérifier `nm -D --defined-only libgmsh.so | grep -c METIS_` = 0. Symptôme typique : « Memory allocation failed for OMETIS: cptr » (détails : skill `cpu-comparison` de GPUPaperNB1, tracker #0020).
- OpenMP : avec un backend GPU, ddm met gmshfem en série pendant `pre()`/`assemble()`/`solve()` (`FemSerialScope`, `Options::maxThreads`) ; `-backend none` profite des threads de gmshfem. Pour des milliers de sous-domaines sur GPU, gmshfem compilé avec `-DENABLE_OPENMP=OFF` évite ~20 µs fixes par sous-domaine. `Function::evaluate` (gmshfem) contient des `omp barrier`/`single` orphelins : l'appeler depuis une boucle OpenMP de ddm exige `#pragma omp parallel num_threads(1)` autour (#0013). Ne pas paralléliser une boucle qui crée ou détruit des arbres d'expressions gmshfem (mutex global de `MemoryPoolAllocator`).
- `-dofPoolSize` force la taille de pool des dofs ; par défaut `common::dofPoolSize` l'estime par champ (formule dans le code). Pour comparer le CPU de deux branches, utiliser le même gmshfem.
- `Function::evaluate` agrandit `values` mais ne le réduit jamais : un vecteur neuf par appel, ou ne garder que `points.size() / 3` valeurs.
- GMRES single-RHS : `-ksp_gmres_restart` si passé, sinon `min(maxIter, 1000)` (`Solvers.cpp`).
- Multi-RHS : `numRhs` est calculé dans `assemble()` et passé par `setNumRhs` avant l'upload (cuDSS dimensionne ses buffers dans `uploadRHSMatrix`). Pas d'aliasing `Gread`/`superG` : cuDSS et MagmaSchur les lisent sur place (`MatDenseCUDAPlaceArray`, `_borrowGread`), `allocateGread` ne fait que vérifier les tailles ; `_dB_array` n'est reconstruit que si le pointeur change (`_dBArrayBase` à remettre à `nullptr` si `_dB_array` est réécrit ailleurs). Sans HPDDM, `KSPMatSolve` résout colonne par colonne : le backend doit reconnaître une colonne seule à sa taille dans `updateFactRHS` (`readSize`, `_columnGread`), sinon Y = X − X.
- `gpumemcpy`/`gpumemcpy2D` synchronisent tout le device. PETSc tourne sur le stream CUDA par défaut (NULL, `PETSC_STREAM_DEFAULT`, vérifié) : ordre implicite côté GPU avec les streams de `cudaStreamCreate` (file MAGMA), pas de sync hôte nécessaire entre les deux (sauf stream `NonBlocking`). Le premier `KSPMatSolve` paie ~20 ms de chargement paresseux des noyaux (`CUDA_MODULE_LOADING=EAGER` le déplace).
- `MatRestoreRow` remet `ncols` à 0 : le lire avant.
- `cuDSSSchurBackend` et `RocSchurBackend` sont dépréciés : ne pas les faire évoluer.

## Mesures locales
- GPU du portable plafonné à ~35 W : comparer des temps de noyaux à taux d'occupation égal seulement (`nsys --gpu-metrics-devices=all`). Un seul GPU : profiler à 1 rang (à plusieurs, `VecScatterEnd` gonfle).
- `-log_view` affiche `n/a` pour les events GPU sans `-log_view_gpu_time`. `nsys profile -t cuda` + `sqlite3` sur `CUPTI_ACTIVITY_KIND_MEMCPY` identifie les transferts par leur taille.
