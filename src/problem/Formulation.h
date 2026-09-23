// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_FORMULATION
#define H_GMSHDDM_FORMULATION

#include "InterfaceCompoundField.h"
#include "InterfaceField.h"
#include "SubdomainCompoundField.h"
#include "SubdomainField.h"

#include <gmshfem/Formulation.h>
#include <unordered_map>
#include <map>
#include <vector>

#include <petsc.h>

#include "GPUBackend.h"

typedef struct _p_Mat *Mat;
typedef struct _p_Vec *Vec;
typedef struct _p_KSP *KSP;
typedef struct _p_PetscSF *PetscSF;
typedef int PetscErrorCode;
typedef PetscSF VecScatter;

namespace gmsfem {
  namespace system {
    class AbstractMonitor;
  }
}

namespace gmshddm
{


  namespace problem
  {

    template< class T_Scalar >
    int MatVectProductA(Mat A, Vec X, Vec Y);
    template< class T_Scalar >
    int MatVectProductI_A(Mat A, Vec X, Vec Y);
    template< class T_Scalar >
    int MatVectProductAAlgebraic(Mat A, Vec X, Vec Y);
    template< class T_Scalar >
    int MatVectProductI_AAlgebraic(Mat A, Vec X, Vec Y);
    template< class T_Scalar >
    int MatVectProductImplAlgebraic(Mat A, Vec X, Vec Y, bool IA);
    template< class T_Scalar >
    int MatVectProductImpl(Mat A, Vec X, Vec Y, bool IA);
    template< class T_Scalar >
    int MatMatProductImpl(Mat A, Mat X, Mat Y, bool IA);
    template< class T_Scalar >
    int MatMatProductA(Mat A, Mat X, Mat Y);
    template< class T_Scalar >
    int MatMatProductI_A(Mat A, Mat X, Mat Y);

    template< class T_Scalar >
    class AbstractIterativeSolver;

    template< class T_Scalar >
    class Formulation
    {
     private:
      const std::string _name;
      std::vector< gmshfem::problem::Formulation< T_Scalar > * > _volume;
      std::vector<std::set<unsigned int>> _topology;
      std::unordered_map< field::InterfaceFieldInterface< T_Scalar > *, field::InterfaceFieldInterface< T_Scalar > * > _interfaceFields;
      std::unordered_map< unsigned int, std::vector< unsigned long long > > _interfaceMapping;
      Mat _B = nullptr; // Multi RHS on the interfaces
      std::unordered_map< unsigned int, Mat > _volumeSols;
      std::unordered_map< unsigned int, Mat > _volumePhysicalSols;
      std::unordered_map< unsigned int, Mat > _volumeRHSs;
      std::unordered_map< unsigned int, Vec > _localGs; // TODO not do that
      std::unordered_map< unsigned int, unsigned int> _localGsCudaPtr;
      std::unordered_map< unsigned int, unsigned int> _localGsSize;
    
      std::shared_ptr< gmshfem::problem::EntitiesHolder > _entitiesHolder;
    
    public:
      GPUBackendType _gpuBackendType = GPUBackendType::NONE;
      std::unique_ptr<gmshfem::system::AbstractMonitor> _monitor;

      unsigned int _numberOfIterations;
      bool _physicalCommutator;
      bool _artificialCommutator;
      bool _IA;
      std::set< unsigned int > _physicalSourceTerms;
      std::set< unsigned int > _artificialSourceTerms;
      std::set< unsigned int > _algebraicArtificialSourceTerms;

      struct {
        std::unordered_map< unsigned, Vec > incomingGVolume;
        std::unordered_map< unsigned, Vec > outgoingGVolume;

        // For multi RHS
        std::unordered_map< unsigned, Mat > incomingGVolumeMat;
        std::unordered_map< unsigned, Mat > outgoingGVolumeMat;
        unsigned rhsCapacity = 1;
        unsigned numRhs = 1; // Max over all subdomains, computed in assemble()

        unsigned localGsize = 0; // Local size of a global G vector (sum over owned subs)
        std::vector<PetscInt> allRStarts; // Shifts for each subdomain

        Vec Gread = nullptr;
        Mat GMatBuffer = nullptr;
        std::unordered_map< unsigned, VecScatter > fromVolumeToInterfaceScatters;
        std::unordered_map< unsigned, Mat> rhsMatricesSparsified;

        VecScatter fromVolumeToInterfaceScatter;

        // For each (field, i, j) we need to map the values of g_ji to the volume dofs of g_ij
        // For each subdomain (i) we have a map from (field, j) to the local dofs of g_ij
        using jgPair = std::pair<unsigned, field::InterfaceFieldInterface< T_Scalar > *>;
        std::vector< std::map<jgPair, std::vector<unsigned long long>> > g_ijIndices;
        std::map<field::InterfaceFieldInterface< T_Scalar > *, unsigned> fieldInterfaceIndices;

        VecScatter globalInterfaceScatter = nullptr;
        // Data to rebuild the global interface scatter
        std::vector<PetscInt> globalInterfaceScatterIndicesOut; // In is a strided vector
        VecScatter blockedGlobalInterfaceScatter = nullptr;
        Vec superG = nullptr;

        Vec superOutgoingGVolume = nullptr;

        // Custom KSP instead of gmshFEM, to customiez subdomain solver
        std::unordered_map< unsigned, KSP > subdomainSolvers;

        std::map<unsigned, IS> interfaceIndices;
        std::map<unsigned, IS> shiftedIdentity;

        std::unordered_map< unsigned, unsigned > interfaceSizes;

        // Only used for //ised loops but could be used instead of isItMySubDomain actually ?
        std::vector< unsigned > myDoms;

      } algebraicHelpers;

      struct {
        // Keys are i, j, field
        std::map<std::tuple<unsigned, unsigned, field::InterfaceFieldInterface< T_Scalar > *>, std::unordered_map< unsigned long long, unsigned long long > > edgeMap;
        std::map<std::tuple<unsigned, unsigned, field::InterfaceFieldInterface< T_Scalar > *>, std::unordered_map< unsigned long long, unsigned long long > > faceMap;

      } EdgeAndFaceTagsMap;

      // GPU stuff
      GPUBackend<T_Scalar>* _gpuBackend = nullptr;
      std::unordered_map< unsigned, std::pair< unsigned long long, unsigned long long > > _offsets;

      std::unordered_map< unsigned long long, gmshfem::algebra::MatrixCRS<T_Scalar> > _mats;
      std::unordered_map< unsigned long long, Mat > _matsPetsc;

     protected:
      void _runIterationOperations(const unsigned int iteration, const gmshfem::scalar::Precision< T_Scalar > rnorm);
      std::vector< gmshfem::scalar::Precision< T_Scalar > > _blockResidual; // Multi RHS : one norm per iteration for the whole block
      gmshfem::algebra::Vector< T_Scalar > _sortDofValues(const gmshfem::algebra::Vector< T_Scalar > &vector, const unsigned int fieldTag);
      void _fillG(const T_Scalar *array);
      void _fromPetscToInterfaceFields(Vec g);
      void _buildEdgeAndFaceTagsMap();

      PetscErrorCode _fromPetscToAlgebraicRHS(Vec g);
      PetscErrorCode _fromPetscToAlgebraicMultiRHS(Mat g);
      PetscErrorCode _checkRhsCapacity(const unsigned int capacity);
      void _offsetOfDomain();
      bool _isAlgebraic() const;

      void _preProVolume();
      void _infoNumberOfDofs() const;
      void _assembleAllVolume();
      PetscErrorCode _solveAllVolumeAndExtractRhs();

      void _activateBilinear (const unsigned long long idom);
      void _deactivateBilinear (const unsigned long long idom);

      void _toggleAlgebraicSourceTerms(bool enable);
      unsigned int _getShift(const field::InterfaceFieldInterface< T_Scalar > *field, const unsigned i, const unsigned j) const;
      void _preproAlgebraic();
      void _setupG_ijIndices();
      PetscErrorCode _setupGlobalInterfaceScatter();
      PetscErrorCode _setupSubdomainKSP();
      PetscErrorCode _clearSubdomainKSP();

     public:
      Formulation(const std::string &name, const std::vector< std::vector< unsigned int > > &topology);
      Formulation(const std::string &name, const std::vector< gmshfem::problem::Formulation< T_Scalar > * > &volume, const std::vector< std::map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > &surface);
      Formulation(const std::string &name, const std::vector< std::vector< unsigned int > > &topology, GPUBackendType useMagma);
      Formulation(const std::string &name, const std::vector< gmshfem::problem::Formulation< T_Scalar > * > &volume, const std::vector< std::map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > &surface, GPUBackendType useMagma);
      ~Formulation();

      unsigned int size() const;
      unsigned int size(unsigned int i) const;
      std::tuple<size_t, size_t, size_t> getNumNNZandIntegers(unsigned int i) const;

      const gmshfem::function::ScalarFunction< T_Scalar > physicalSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);
      const gmshfem::function::VectorFunction< T_Scalar > physicalSource(const gmshfem::function::VectorFunction< T_Scalar > &f);
      void physicalSourceTerm(const unsigned int termTag);
      const gmshfem::function::ScalarFunction< T_Scalar > artificialSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);
      const gmshfem::function::VectorFunction< T_Scalar > artificialSource(const gmshfem::function::VectorFunction< T_Scalar > &f);
      void artificialSourceTerm(const unsigned int termTag);
      void algebraicArtificialSourceTerm(const unsigned int termTag);
      void togglePhysicalAndArtificialSourceTerms();

      void fromPetscToFullSolution(Vec g, bool sameMatrixWithArtificialAndPhysicalSources = false);


      bool checkSameMVPonOnes(int mode = 0);
      bool checkCorrectMMP(int mode = 0);

      void addInterfaceField(field::InterfaceFieldInterface< T_Scalar > &interfaceField);
      void addInterfaceField(field::InterfaceFieldInterface< T_Scalar > &interfaceField, field::InterfaceFieldInterface< T_Scalar > &interfaceFieldMapping);
      field::InterfaceFieldInterface< T_Scalar > *getInterfaceField(const std::string &name) const;

      gmshfem::problem::Formulation< T_Scalar > &operator()(unsigned int i);
      gmshfem::problem::Formulation< T_Scalar > &operator()(unsigned int i, unsigned int j);

      gmshfem::common::Timer pre(bool mustAssemble = true);
      gmshfem::common::Timer assemble();

      gmshfem::common::Timer solve(const std::string &solver, const double tolerance = 1e-6, const int iterMax = 1000, const bool sameMatrixWithArtificialAndPhysicalSources = false, const bool skipFinalSolutionComputation = false);
      gmshfem::common::Timer solve(AbstractIterativeSolver<T_Scalar> &solver, const double tolerance = 1e-6, const int iterMax = 1000, const bool sameMatrixWithArtificialAndPhysicalSources = false, const bool skipFinalSolutionComputation = false);
      gmshfem::common::Timer solveAllAlgebraically(const double tolerance = 1e-6, const int iterMax = 1000, const bool sameMatrixWithArtificialAndPhysicalSources = false, const bool skipFinalSolutionComputation = false);
      void loadSolution(size_t idx);
      gmshfem::algebra::MatrixCCS< T_Scalar > computeMatrix();
      gmshfem::algebra::MatrixCCS< T_Scalar > computeMatrixBlock();

      void setSolutionIntoInterfaceFields(const std::vector< T_Scalar > &solution);


      unsigned int numberOfIterations() const;

      friend int MatVectProductA< T_Scalar >(Mat A, Vec X, Vec Y);
      friend int MatVectProductI_A< T_Scalar >(Mat A, Vec X, Vec Y);
      friend int MatVectProductAAlgebraic< T_Scalar >(Mat A, Vec X, Vec Y);
      friend int MatVectProductI_AAlgebraic< T_Scalar >(Mat A, Vec X, Vec Y);
      friend int MatMatProductI_A< T_Scalar >(Mat A, Mat X, Mat Y);
      friend int MatMatProductA< T_Scalar >(Mat A, Mat X, Mat Y);
      friend int MatVectProductImpl< T_Scalar >(Mat A, Vec X, Vec Y, bool IA);
      friend int MatVectProductImplAlgebraic< T_Scalar >(Mat A, Vec X, Vec Y, bool IA);
      friend int MatMatProductImpl< T_Scalar >(Mat A, Mat X, Mat Y, bool IA);


      // T_Scalar, PetscScalar, T_Interger
      template< class T_Scalar1, class T_Scalar2, class T_Integer >
      struct PetscInterface {

        static const T_Scalar1 *arrayInterface(const T_Scalar2 *array, const T_Integer size)
        {
          T_Scalar1 *ret = new T_Scalar1[size];
#ifdef HAVE_OPENMP
#pragma omp parallel for
#endif
          for(T_Integer i = 0; i < size; ++i) {
            ret[i] = T_Scalar1(array[i]);
          }
          return ret;
        }

        static void freeArray(const T_Scalar1 *array)
        {
          delete[] array;
        }
      };

    };


  } // namespace problem


} // namespace gmshddm

#endif // H_GMSHDDM_FORMULATION
