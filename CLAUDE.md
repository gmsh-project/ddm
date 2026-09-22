# gmshddm

## Build
- gmshfem (dépendance) : `~/Source/fem/build`, ddm : `~/Source/ddm/build` (`make -j 16`, CUDA + cuDSS activés). Les tutos linkent la lib installée : `sudo make install` nécessaire pour qu'un tuto voie les changements.
- Exemple de lancement : `tutorials/helmholtz/3dCube/build/quickCompile.sh`.
- Tester sans sudo : `cmake --install build --prefix <dir>` (l'erreur sur `install_manifest.txt`, qui appartient à root, est sans conséquence), puis compiler une copie du tuto avec `-DGMSHDDM_LIB=<dir>/lib64/libgmshddm.so -DGMSHDDM_INC=<dir>/include` et lancer avec `LD_LIBRARY_PATH=<dir>/lib64:$LD_LIBRARY_PATH` et `-use_gpu_aware_mpi 0`. PETSc est en complexe **simple** précision (`arch-linux-c-opt-single`).
- Cas multi-RHS rapide : 3dCube avec 2 sources (`sources.emplace_back`), `-nDom 8 -lc 0.1 -order 2 -fullmesh 1 -ddm_ksp_max_it 60`. Comparer `-backend none` et `cudss` : les résidus HPDDM doivent coïncider (22 itérations).

## Pièges GPU / multi-RHS
- `allocateGread` fait pointer `Gread` / `superG` sur le buffer RHS du backend (`_batch_b_values_d` pour cuDSS). Détruire ou recréer ces `Vec` ensuite casse cet aliasing, donc `_checkRhsCapacity` n'est appelé qu'une fois, au début de `solveAllAlgebraically`.
- Le nombre de RHS (`algebraicHelpers.numRhs`) est calculé dans `assemble()` et passé au backend via `setNumRhs` avant l'upload, parce que cuDSS dimensionne ses buffers dans `uploadRHSMatrix`.
- MAGMA (2.9) n'a pas de `getrs_nopiv_vbatched` : il est déclaré dans `GPUBackend.h` et défini dans `GPUBackend.cpp` (sous `HAVE_MAGMA`, 2 `trsm_vbatched`, complexe seulement).
- cuDSS : X (`_batch_x_values_d`) est un seul dense col-major `m_total × numRhs` (ld = `m_total`, ptr_i = base + `_rowOffsets[i]`). La colonne 0 correspond donc à l'ancienne disposition single-RHS. Le batch cuDSS accepte `ld > nrows` (vérifié en 0.8).
- `_sparseFullMatrix` (cuDSS) : les lignes vides reçoivent un zéro explicite, sinon PETSc passe en compressed rows, que le SpMM cuSPARSE refuse (`CUSPARSE_STATUS_INVALID_VALUE`). Attention, `MatRestoreRow` remet `ncols` à 0 : il faut lire `ncols` avant.
- Sans HPDDM, `KSPMatSolve` résout colonne par colonne, donc passe par le chemin single-RHS (`Gread`).
