// Convert MatrixCrs to dense magma matrix

#ifndef H_GPU_BACKEND
#define H_GPU_BACKEND

#include "gmshddmDefines.h"

#ifdef HAVE_MAGMA
#include <magma_v2.h>
// MAGMA has no getrs_nopiv_vbatched : shared by the MAGMA backends, defined in GPUBackend.cpp
magma_int_t magma_zgetrs_nopiv_vbatched(magma_trans_t trans, magma_int_t* n, magma_int_t* nrhs, magmaDoubleComplex **dA_array, magma_int_t* ldda, magmaDoubleComplex **dB_array, magma_int_t* lddb, magma_int_t *info_array, magma_int_t batchCount,  magma_queue_t queue);
magma_int_t magma_cgetrs_nopiv_vbatched(magma_trans_t trans, magma_int_t* n, magma_int_t* nrhs, magmaFloatComplex **dA_array, magma_int_t* ldda, magmaFloatComplex **dB_array, magma_int_t* lddb, magma_int_t *info_array, magma_int_t batchCount,  magma_queue_t queue);
#endif // HAVE_MAGMA

void gpumemset(void* ptr, int value, size_t numBytes);
void gpumemcpy(void* dst, const void* src, size_t numBytes);
void gpumemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height);

// dense[idx[k]] = vals[k] on the device (idx/vals/dense are device pointers). valueType: 0 complex float,
// 1 complex double, 2 float, 3 double. stream is the cudaStream_t of the caller's queue. CUDA only:
// gpuScatterAvailable() is false otherwise and callers must densify on the host.
bool gpuScatterAvailable();
void gpuScatter(void* dense, size_t denseSize, const int64_t* idx, const void* vals, size_t nnz, int valueType, void* stream);
// vals[k] = dense[idx[k]], same conventions as gpuScatter
void gpuGather(const void* dense, size_t denseSize, const int64_t* idx, void* vals, size_t nnz, int valueType, void* stream);

#include <gmshfem/Formulation.h>
#include <unordered_map>
#include <map>
#include <vector>
#include <complex>
#include <petsc.h>
#include <iostream>

// PETSc dense matrices on the device (CUDA or HIP)
bool isDeviceDense(Mat A);
// data : optional device storage (lda = m) owned by the caller
PetscErrorCode createDeviceDense(MPI_Comm comm, PetscInt m, PetscInt n, PetscInt M, PetscInt N, Mat *A, PetscScalar *data = nullptr);
PetscErrorCode deviceDenseLike(Mat like, Mat *dev);
PetscErrorCode copyDense(Mat src, Mat dst);
// Forward INSERT scatter x -> y through a plain PetscSF (roots in x, leaves in y), for SFs built by
// PetscSFCreateStridedSF, which VecScatterBegin cannot use (no vscat setup)
PetscErrorCode sfBcastVec(PetscSF sf, Vec x, Vec y);
// Multi-RHS forward scatter through the single column SF : g (m x n, ld m, device) is transposed so that the n
// values of a row are contiguous, sent as one MPI unit of n scalars, and transposed back into y (m x n, ld m).
// Returns PETSC_ERR_SUP without CUDA, so that the caller falls back to another scatter.
PetscErrorCode sfBcastColumnsTransposed(PetscSF sf1, PetscInt m, PetscInt n, const PetscScalar *g, Vec y);
// C = A - B on the device (m x n, column-major, leading dimensions lda/ldb/ldc). PETSC_ERR_SUP without CUDA.
// vals[k] = dense[idx[k]] on the device (32-bit indices), on PETSc's stream. PETSC_ERR_SUP without CUDA.
// Creates the cuSPARSE handle of gpuGatherVec ahead of time, so that its cost stays out of timed loops (no-op without CUDA)
PetscErrorCode gpuGatherInit();
PetscErrorCode gpuGatherVec(const PetscScalar *dense, size_t denseSize, const int *idx, PetscScalar *vals, size_t n);
PetscErrorCode deviceAminusB(PetscInt m, PetscInt n, const PetscScalar *A, PetscInt lda, const PetscScalar *B, PetscInt ldb, PetscScalar *C, PetscInt ldc);

#define FMULS_GETRF(m_, n_) ( ((m_) < (n_)) \
    ? (0.5 * (m_) * ((m_) * ((n_) - (1./3.) * (m_) - 1. ) + (n_)) + (2. / 3.) * (m_)) \
    : (0.5 * (n_) * ((n_) * ((m_) - (1./3.) * (n_) - 1. ) + (m_)) + (2. / 3.) * (n_)) )
#define FADDS_GETRF(m_, n_) ( ((m_) < (n_)) \
    ? (0.5 * (m_) * ((m_) * ((n_) - (1./3.) * (m_)      ) - (n_)) + (1. / 6.) * (m_)) \
    : (0.5 * (n_) * ((n_) * ((m_) - (1./3.) * (n_)      ) - (m_)) + (1. / 6.) * (n_)) )
#define FLOPS_ZGETRF(m_, n_) (6. * FMULS_GETRF((double)(m_), (double)(n_)) + 2.0 * FADDS_GETRF((double)(m_), (double)(n_)) )

#define FMULS_GETRS(n_, nrhs_) ((nrhs_) * (n_) *  (n_)      )
#define FADDS_GETRS(n_, nrhs_) ((nrhs_) * (n_) * ((n_) - 1 ))
#define FLOPS_ZGETRS(n_, nrhs_) (6. * FMULS_GETRS((double)(n_), (double)(nrhs_)) + 2.0 * FADDS_GETRS((double)(n_), (double)(nrhs_)) )

#define FMULS_GEMV(m_, n_) ((m_) * (n_) + 2. * (m_))
#define FADDS_GEMV(m_, n_) ((m_) * (n_)           )
#define FLOPS_ZGEMV(m_, n_) (6. * FMULS_GEMV((double)(m_), (double)(n_)) + 2.0 * FADDS_GEMV((double)(m_), (double)(n_)) )

namespace gmshddm
{
  namespace problem
  {

    enum class GPUBackendType
    {
      MAGMA,
      CUDSS,
      GINKGO,
      SUPERLU,
      MAGMASCHUR,
      MAGMASCHURBATCH,
      CUDSSSCHUR,
      ROCM,
      ROCMSCHUR,
      NONE
    };

    const std::unordered_map<std::string, GPUBackendType> backendMap = {
      {"magma", GPUBackendType::MAGMA},
      {"cudss", GPUBackendType::CUDSS},
      {"ginkgo", GPUBackendType::GINKGO},
      {"superlu", GPUBackendType::SUPERLU},
      {"magmaschur", GPUBackendType::MAGMASCHUR},
      {"magmaschurbatch", GPUBackendType::MAGMASCHURBATCH},
      {"cudssschur", GPUBackendType::CUDSSSCHUR},
      {"rocm", GPUBackendType::ROCM},
      {"rocmschur", GPUBackendType::ROCMSCHUR},
      {"none", GPUBackendType::NONE}
    };

    template< class T_Scalar > // Magma Scalar and not Template Scalar because Magna can't handle std::complex
    class GPUBackend
    {
      public:
        GPUBackend() {};
        virtual ~GPUBackend() {};

        double min = std::numeric_limits<double>::max();
        double max = 0;
        double avg = 0;
        double gflops = 0;
        size_t itCount = 0;
        unsigned long long _numMatrices;
        int _lda = 0;
        int _ldda = 0;
        size_t data = 0;
        bool usesSchur = false;
        bool needsVolumeSizes = false; // receives the volume size of each local matrix in uploadLocalSystemMatrices
        bool usesPetscMats = false;
        bool _first = true;

        // Process unordered map of CRS matrices to be used in batched routines
        virtual bool uploadLocalSystemMatrices(std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar>> &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices);
        virtual bool uploadLocalSystemMatrices(std::unordered_map< unsigned long long, Mat > &_mats, std::vector<unsigned int> myDoms, std::unordered_map< unsigned long long, PetscInt> & indices);
        virtual void setNumRhs(unsigned numRhs); // Appelé avant uploadLocalSystemMatrices pour dimensionner les buffers RHS
        virtual void uploadLocalSystemRHS(std::unordered_map< unsigned int, Mat > &_rhs, unsigned numRhs);
        virtual void factAndSolve(); // Premier solve qui donne la factorisation LU pour les matrices
        virtual void solve(); // Solve une fois qu'on a la factorisation LU avec un nouvbeau RHS (partie "directe" du solveur DDM en gros)
        virtual void updateFactRHS(Vec& Gread); // Met à jour le RHS (sparse)
        virtual void uploadMultiplicationRHS(std::unordered_map< unsigned, Vec >& _updatedRHS); // Met à jour le RHS de la multiplication
        virtual void uploadMultiplicationRHS(std::unordered_map< unsigned, Mat >& _updatedRHS); // Met à jour le RHS de la multiplication
        virtual void getSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt); // Récupère la solution
        virtual void getSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt); // Récupère la solution
        virtual void scatterToInterface(Mat Y); // Multi RHS : extrait les DOFs d'interface de toutes les colonnes vers le bloc local de Y
        virtual void getFinalSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt);
        virtual void getFinalSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt); // Récupère la solution finale (avec les parties internes) (seulement utile pour Schur sinon praeille que getSolution)
        virtual void getFirstSolution(std::unordered_map< unsigned, Vec >& _whereToPutIt);
        virtual void getFirstSolution(std::unordered_map< unsigned, Mat >& _whereToPutIt); // Récupère la solution finale (avec les parties internes) (seulement utile pour Schur sinon praeille que getSolution)
        virtual void uploadRHSMatrix(std::unordered_map< unsigned, Mat>& rhsMatricesSparsified);
        //void setMultRHS(std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize);
        virtual void createOutgoingGVolumes(VecScatter &fromVolumeToInterfaceScatter, std::unordered_map< unsigned, unsigned >& _interfaceSizes, std::map<unsigned, IS>& _interfaceIndices, std::map<unsigned, IS> &_shiftedIdentity, unsigned localGSize, Vec &outgoingGVolumeVec, std::unordered_map< unsigned, Vec > &outgoingGVolumes);
        virtual void allocateGread(Vec& Gread, unsigned localGSize, std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr, std::unordered_map< unsigned int, unsigned int> _localGsSize);
        virtual void computeFlops();

      private:
        
    };



  } // namespace problem

} // namespace gmshddm

#endif // H_MAGMA_HELPER