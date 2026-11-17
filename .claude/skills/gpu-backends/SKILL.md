---
name: gpu-backends
description: Internes des backends GPU de gmshddm (MagmaSchurBackend / magmaschurbatch, cuDSSBackend, MagmaBackend Dn. LU, gpugmres multi-RHS) - algorithme, planification des lots, variables GMSHDDM_*, pièges multi-RHS et méthode de validation locale. À utiliser avant de modifier ou de déboguer un backend GPU, un OOM GPU, ou le chemin multi-RHS.
---

# Backends GPU de gmshddm

## Schur (MagmaSchurBackend, `magmaschur` et `magmaschurbatch`)
- Par sous-domaine : A (n_v×n_v, volume), C (n_s×n_v), D (n_s×n_s, masse d'interface, bloc-diagonale par interface, 1-2 % de remplissage), second membre artificiel R (`Mult`, n_v×n_s) et E. On élimine u : h = M g + h⁰, M = D⁻¹(E + C A⁻¹ R), dense n_s×n_s (`_d_Schur`). GMRES ne voit que les inconnues d'interface ; une itération = un produit dense par les M_i (gemv, ou gemm batché en multi-RHS). Reconstruction : u = A⁻¹(f − R g*).
- Ordre dans un lot : S = C·(A⁻¹R), X = −C·u⁰, S −= E, puis un seul `getrf(D)` résout X et S. Pic par lot = max(A²+AB, B²+2AB, 2B²) (`batchCost`, juste à ~1 % près).
- Mode batch (`magmaschurbatch`) : lots planifiés sur 95 % de la VRAM libre (et un budget de staging hôte), en réservant nRHS colonnes + le tampon du scatter. Ne garde ni les facteurs de A ni A⁻¹R : la reconstruction refactorise A par lots. Streaming (`GMSHDDM_SCHUR_STREAM_COMPLEMENT=1`) : le complément reste en VRAM ; sinon il est accumulé dans `_h_Schur` (RAM) et envoyé d'un bloc avant GMRES. En streaming, si le plus gros sous-domaine ne tient pas après le complément : exception explicite (rang, sous-domaine, tailles).
- Densification : scatter GPU par défaut (paires (index int64, valeur) envoyées par morceaux de 2^24, `cusparseScatter`), `GMSHDDM_SCHUR_GPU_SCATTER=0` revient à l'hôte. Tampons ≥ 64 Mio des lots dans un pool ordonné par flux (`cudaMallocFromPoolAsync`), `GMSHDDM_SCHUR_ASYNC_ALLOC=0` le désactive. Staging hôte épinglé : opt-in `GMSHDDM_SCHUR_PINNED_STAGE=1` (perte nette en général). `GMSHDDM_SCHUR_MINIMIZE_MEMORY` : 16 lots fixes (section 4).
- Logs utiles : « Batch k phase times », « Batch k H2D », « Batch k overhead », « Batch k VRAM … planned … measured peak », « finalSolution batch k phase times », « Streaming complement : _d_Schur (X GB) » (Gio).
- Sous-domaines minuscules (vides) : MAGMA vbatched « had an illegal value », résultat faux. Les checkers vbatched écrivent un flag dans `ld[batchCount]` : tableaux de ld alloués à `currBatchSize + 1`.
- `ranksOnThisNode` retombe sur la taille de `MPI_COMM_WORLD` sans `OMPI_COMM_WORLD_LOCAL_SIZE` ni `SLURM_NTASKS_PER_NODE` (budget hôte sous-estimé).

## Sp. LU (cuDSSBackend)
- LU par blocs : deux batchs cuDSS (C et M) + couplage L en matrice creuse globale (`_Lmat`, SpMM). Désactivée si un sous-domaine a n_v = 0 ou n_s = 0 ; `GMSHDDM_CUDSS_FULL_LU=1` revient à la LU complète (cuDSS stocke sinon le bloc nul : +25-35 % de facteurs).
- Epsilon de pivot 1e-12 par défaut en simple (`GMSHDDM_CUDSS_PIVOT_EPS`) : le défaut de cuDSS (1e-5, absolu) perturbait les pivots du bloc M (plateau d'erreur, itérations en trop). Log « perturbed pivots = N ».
- Multi-thread de l'analyse : `cudssSetThreadingLayer` appelé si `CUDSS_THREADING_LIB=<lib cuDSS>/libcudss_mtlayer_gomp.so` est exporté (avec `OMP_NUM_THREADS`) ; l'analyse fait ~85 % de `factAndSolve`.
- X = un dense `m_total × numRhs` (ld `m_total`). `_sparseFullMatrix` : zéro explicite sur les lignes vides (sinon compressed rows, refusées par le SpMM). `cudssMatrixCreateBatch*` gardent l'adresse des tableaux hôte de tailles : ne pas les détruire avant `cudssExecute`. `cusparseGather` exige un alignement de 16 octets (sinon repli sur `VecScatter`). cuDSS n'est pas reproductible au bit près : valider par l'écart relatif (~1e-6), pas par md5. cuDSS 1.0 : solve multi-RHS plus lent que 0.8.

## Dn. LU (MagmaBackend)
- LU par blocs (C et M factorisés séparément, gemv/gemm pour le couplage), stockage sans le bloc nul ; `GMSHDDM_MAGMA_FULL_LU=1` pour l'ancienne. `magma_setvector` déborde si ΣNᵢ² > 2³¹ (copie par morceaux). Multi-RHS : X dense `_nTotal × nRHS`, `_d_lddx`. MAGMA n'a pas de `getrs_nopiv_vbatched` (défini dans `GPUBackend.cpp`).

## Multi-RHS
- `gpugmres` (`KSPGPUGMRES.cpp`) : p GMRES indépendants menés ensemble (critère par colonne, le « block residual » est le max), base de Krylov m × p × (restart+1) sur le GPU d'un seul bloc (souvent le vrai obstacle mémoire). Affiche « gpugmres : GPU memory used … ». n = 1 avec `-blockSolve 1` y passe aussi.
- Scatter global multi-colonnes : transposé (`sfBcastColumnsTransposed`, SF à 1 colonne avec une unité MPI de nRHS scalaires) avec CUDA ; sinon SF strié (`PetscSFCreateStridedSF`, lent en local). `VecScatterBegin` ne marche pas sur un SF strié.
- Tags MPI des échanges d'interface : `ddmInterfaceTag` = (2·indice d'interface entre les deux rangs + sens)·nFields + f ; l'ancien (a·nDom + b)·nFields + f entrait en collision après réduction modulo `MPI_TAG_UB` dès quelques milliers de sous-domaines par rang.
- `gpugmres` en détail : restart `-ddm_ksp_gmres_restart` ou `-ksp_gmres_restart` (préfixé prioritaire, 30 par défaut) ; produit bloc via `KSPGPUGMRESSetBlockOperator(MatMatProductI_A)` (le produit du shell n'est enregistré que pour `MATDENSE`). Base = un seul buffer (`V[i]` = m × p à `Vbase + i·m·p`), Gram-Schmidt CGS sur toutes les colonnes (`gemvStridedBatched`), réorthogonalisation selon `-ddm_ksp_orthogonalization_cgs_refinement_type` (`refine_ifneeded`). Ne pas remplacer la norme explicite par ‖w‖² − Σ|h|² (divergence après ~15 itérations). Après une écriture cuBLAS dans une Mat `V[i]` : `PetscObjectStateIncrease`. `PetscDeviceArrayCopy` refuse les pointeurs hôte non alloués par PETSc : `cudaMemcpyAsync` sur `PetscGetCurrentCUDAStream`. Les gemv `OP_C` sont limités par la bande passante : seul le nombre de lectures de la base compte.
- HPDDM garde sa base sur l'hôte, sauf avec la branche PETSc `jolivet/feature-ksphpddm-cuda` (B et X en Mat CUDA, `-ddm_ksp_type hpddm`) : mêmes performances que `gpugmres` en local. Pour valider contre HPDDM : `-ddm_ksp_view_final_residual`.
- Voir aussi `CLAUDE.md` (pièges `Gread`/`superG`, `setNumRhs`, `KSPMatSolve` colonne par colonne).

## Valider un changement en local
- Petit cas GO_3D_OBS 1 rang : générer avec `-genMeshOnly -genNp 1`, copier le `*_rank0.msh` dans `-iopath` (sinon `-loadMesh` régénère un maillage différent), puis `mpirun --bind-to none -np 1 -x LD_LIBRARY_PATH ./ddm -nDom 30 -order 2 -freq 0.4 -G 4 -useAdaptive -heterogenous -fullmesh 0 -loadMesh -backend magmaschurbatch -use_gpu_aware_mpi 0 -saveSolution 1 -iter 200 -ksp_gmres_restart 50 -iopath <disque>`. Schur à 4 rangs sur le GPU du portable : OOM (chaque rang planifie sur 95 % de la VRAM).
- Schur et Dn. LU sont déterministes : md5 des solutions identiques ancienne lib / nouvelle lib (relancer aussi la référence après toute régénération : génération multi-thread non déterministe). Pour comparer deux solutions : API Python gmsh, `gmsh.view.getHomogeneousModelData`.
- `MagmaSchurBackend.cpp` seul recompile en ~10 s (`make` dans `build`). Changement d'en-tête de gmshfem (ex. `EntitiesHolder`) : réinstaller gmshfem PUIS recompiler gmshddm, sinon corruption silencieuse.
- Profilage : `-log_view -log_view_gpu_time` (sinon « n/a »), nom de fichier distinct par run ; `perf.data` sur disque ; `timeout -s INT` pour que perf finalise ; jamais `pkill -f` avec un motif présent dans la ligne de commande du shell.
