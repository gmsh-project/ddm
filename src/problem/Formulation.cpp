#include "Formulation.h"
#include "petsc.h"
#include "mpi.h"
#include <gmshfem/CSVio.h>
#include <gmshfem/Message.h>
#include <gmshfem/Vector.h>

namespace gmshddm
{


  namespace problem
  {


    template< class T_Scalar >
    Formulation< T_Scalar >::Formulation(const std::string &name, const std::vector< std::vector< unsigned int > > &topology) :
      _name(name), _volume(), _surface(topology.size()), _interfaceFields(), _rhs(), _absoluteResidual(), _relativeResidual(), _physicalCommutator(false), _artificialCommutator(false), _IA(false)
    {
      for(unsigned int i = 0; i < topology.size(); ++i) {
        gmshfem::msg::debug << "Create volume formulation (" << i << ")." << gmshfem::msg::endl;
        _volume.push_back(new gmshfem::problem::Formulation< T_Scalar >("volume_" + std::to_string(i)));
        for(unsigned int ii = 0; ii < topology[i].size(); ++ii) {
          const unsigned int j = topology[i][ii];
          gmshfem::msg::debug << "Create surface formulation (" << i << ", " << j << ")." << gmshfem::msg::endl;
          _surface[i].emplace(j, new gmshfem::problem::Formulation< T_Scalar >("surface_" + std::to_string(i) + "_" + std::to_string(j)));
        }
      }
    }

    template< class T_Scalar >
    Formulation< T_Scalar >::Formulation(const std::string &name, const std::vector< gmshfem::problem::Formulation< T_Scalar > * > &volume, const std::vector< std::unordered_map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > &surface) :
      _name(name), _volume(volume), _surface(surface), _interfaceFields(), _rhs(), _absoluteResidual(), _relativeResidual(), _physicalCommutator(false), _artificialCommutator(false), _IA(false)
    {
    }

    template< class T_Scalar >
    Formulation< T_Scalar >::~Formulation()
    {
      for(std::size_t i = 0; i < _volume.size(); ++i) {
        delete _volume[i];
      }
      for(std::size_t i = 0; i < _surface.size(); ++i) {
        for(auto it = _surface[i].begin(); it != _surface[i].end(); ++it) {
          delete it->second;
        }
      }
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::_runIterationOperations(const unsigned int iteration, const gmshfem::scalar::Precision< T_Scalar > rnorm)
    {
      _absoluteResidual.push_back(rnorm);
      _relativeResidual.push_back(rnorm / _absoluteResidual[0]);
      
      int MPI_rank; 
      MPI_Comm_rank(MPI_COMM_WORLD, &MPI_rank); 
      if ( MPI_rank == 0 ) {
        gmshfem::msg::info << "Iteration " << iteration << ": absolute residual = " << _absoluteResidual.back() << ", relative residual = " << _relativeResidual.back() << gmshfem::msg::endl;
      }
    }
    
    template< class T_Scalar >
    const gmshfem::function::ScalarFunction< T_Scalar > Formulation< T_Scalar >::physicalSource(const gmshfem::function::ScalarFunction< T_Scalar > &f)
    {
      return commutator(f, &_physicalCommutator);
    }

    template< class T_Scalar >
    const gmshfem::function::VectorFunction< T_Scalar > Formulation< T_Scalar >::physicalSource(const gmshfem::function::VectorFunction< T_Scalar > &f)
    {
      return commutator(f, &_physicalCommutator);
    }

    template< class T_Scalar >
    const gmshfem::function::ScalarFunction< T_Scalar > Formulation< T_Scalar >::artificialSource(const gmshfem::function::ScalarFunction< T_Scalar > &f)
    {
      return commutator(f, &_artificialCommutator);
    }

    template< class T_Scalar >
    const gmshfem::function::VectorFunction< T_Scalar > Formulation< T_Scalar >::artificialSource(const gmshfem::function::VectorFunction< T_Scalar > &f)
    {
      return commutator(f, &_artificialCommutator);
    }

    template< class T_Scalar >
    void Formulation< T_Scalar >::addInterfaceField(field::InterfaceFieldInterface< T_Scalar > &interfaceField)
    {
      _interfaceFields.push_back(&interfaceField);
    }

    template< class T_Scalar >
    gmshfem::problem::Formulation< T_Scalar > &Formulation< T_Scalar >::operator()(unsigned int i)
    {
      return *_volume[i];
    }

    template< class T_Scalar >
    gmshfem::problem::Formulation< T_Scalar > &Formulation< T_Scalar >::operator()(unsigned int i, unsigned int j)
    {
      return *_surface[i].at(j);
    }

    template< class T_Scalar >
    gmshfem::common::Timer Formulation< T_Scalar >::pre()
    {
      gmshfem::common::Timer time;
      time.tick();
      
      int MPI_rank; int MPI_size;
      unsigned int MPI_Rank; unsigned int MPI_Size;
      MPI_Comm_size(MPI_COMM_WORLD, &MPI_size);
      MPI_Comm_rank(MPI_COMM_WORLD, &MPI_rank); 
      MPI_Rank = (unsigned int) MPI_rank;
      MPI_Size = (unsigned int) MPI_size;
   
      // Initialize MPI variables
      if ( MPI_Rank == 0 ) {
        gmshfem::msg::info << "Pre-process " << _name << "..." << gmshfem::msg::endl;
      }

      if(_interfaceFields.size() == 0) {
        gmshfem::msg::warning << "There is no interface field defined. Perhaps you have forgotten to declare them with 'addInterfaceField' function." << gmshfem::msg::endl;
      }

      // ******************************************************
      // Initialize Kyrlov solver (compute b of (I-A) g^n = b)
      // ******************************************************
      _physicalCommutator = true;
      _artificialCommutator = false;

      int verbose = gmshfem::common::Options::instance()->verbose;
      gmshfem::common::Options::instance()->verbose = 2;
      
      // Pre-process the problem for all subdomains to get the dofs from the neighbours
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->pre();
      }

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          it->second->pre();
        }  
      }

      // Assemble and solve locally on each processor
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          _volume[idom]->assemble();
          _volume[idom]->solve();
        }
      }

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
            it->second->assemble();
            for(auto itTerm = it->second->begin(); itTerm != it->second->end(); ++itTerm) {
              if((*itTerm)->isBilinear()) {
                (*itTerm)->desactivate();
              }  
            }
          } 
        }
      }

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
            it->second->solve();
          }  
        }
      }
      
      gmshfem::common::Options::instance()->verbose = verbose;

      // Gather the interface unknowns
      gmshfem::algebra::Vector< T_Scalar > vectorRHS;
      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        if (idom % MPI_Size == MPI_Rank ) {      
          for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
            for(unsigned int i = 0; i < _interfaceFields.size(); ++i) {
              if(_interfaceFields[i]->isDefined(idom, it->first)) {
                gmshfem::algebra::Vector< T_Scalar > vector;
                (*_interfaceFields[i])(idom, it->first).getVector(vector);
                vectorRHS.concatenate(vector); 
              }
            }
          }
        }
      }
	   
      // MPI operations
	    _rhs_local_size = vectorRHS.size(); // local rhs size per proc
	    std::vector<int> displs(MPI_Size); // displacements vector for MPI_Allgatherv
	    std::vector<int> recvcounts(MPI_Size); // vector containing all local rhs sizes
	    int Global_Length = 0; // total rhs length
	    displs[0] = 0; 
	   
      // All processors get the local sub-problem size in recvcounts
      MPI_Allgather(&_rhs_local_size, 1, MPI_INT, &recvcounts[0], 1, MPI_INT, MPI_COMM_WORLD);
	    for ( unsigned int i = 1 ; i < MPI_Size ; ++i) {
	      displs[i] = displs[i-1] + recvcounts[i-1];
	    }
	   
	    for ( unsigned int j = 0; j < recvcounts.size(); ++j ) {
	      Global_Length += recvcounts[j];
	    } 
	    _rhs.resize(Global_Length); // create a global rhs containing all the interface unknowns from all procs
	    MPI_Allgatherv(&vectorRHS[0], vectorRHS.size(), MPI_DOUBLE_COMPLEX, &_rhs[0], &recvcounts[0], &displs[0], MPI_DOUBLE_COMPLEX, MPI_COMM_WORLD);
      // end of MPI operations

	    time.tock();
      if ( MPI_Rank == 0 ) {
        gmshfem::msg::info << "Pre-process in " << time << "s" << gmshfem::msg::endl;
      }
      return time;
    }

    template< class T_Scalar >
    gmshfem::common::Timer Formulation< T_Scalar >::solve(const std::string &solver, const double tolerance, const int iterMax)
    {
      gmshfem::common::Timer time;
      time.tick();
      
      int MPI_rank; int MPI_size;
      unsigned int MPI_Rank; unsigned int MPI_Size;
      MPI_Comm_size(MPI_COMM_WORLD, &MPI_size);
      MPI_Comm_rank(MPI_COMM_WORLD, &MPI_rank); 
      MPI_Rank = (unsigned int) MPI_rank;
      MPI_Size = (unsigned int) MPI_size;

      if (MPI_Rank == 0) {
        gmshfem::msg::info << "Solve " << _name << gmshfem::msg::endl;
      }
      // ******************************************************
      // Iterative solver
      // ******************************************************

      // PETSc
      Mat A;
      Vec X, Y;
     
      // Create Petsc distributed vectors
      VecCreate(PETSC_COMM_WORLD,&X);
      VecCreate(PETSC_COMM_WORLD,&Y);
      
      // local size per proc and global size
      PetscInt locSize = _rhs_local_size;
      PetscInt globSize = _rhs.size();

      VecSetSizes(X, locSize, globSize);
      VecSetSizes(Y, locSize, globSize);

      VecDuplicate(_rhs.getPetsc(), &X);
      VecDuplicate(_rhs.getPetsc(), &Y);
      
      MatCreateShell(PETSC_COMM_WORLD, locSize, locSize, globSize, globSize, this, &A);
      MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProduct< T_Scalar >);

      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          _volume[idom]->removeSystem();
          _volume[idom]->initSystem();
        }
      }

      _physicalCommutator = false;
      _artificialCommutator = true;

      int verbose = gmshfem::common::Options::instance()->verbose;
      gmshfem::common::Options::instance()->verbose = 2;
      // Assemble the volumic systems for each subdomain
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          _volume[idom]->pre();
          _volume[idom]->assemble();
          for(auto it = _volume[idom]->begin(); it != _volume[idom]->end(); ++it) {
            if((*it)->isBilinear()) {
              (*it)->desactivate();
            }
          } 
        }
      }
      gmshfem::common::Options::instance()->verbose = verbose;

      if(solver == "jacobi") { 
        if ( MPI_Rank == 0 ) {
		      gmshfem::msg::info << "enter jacobi solver" << gmshfem::msg::endl;
        }
        _IA = false;
        Vec W;
        VecCreate(PETSC_COMM_WORLD,&W);
        VecSetSizes(W, locSize, globSize);
        VecDuplicate(_rhs.getPetsc(), &W);
        
        VecSet(X, 0.);
        PetscReal norm = 1;
        int i = 0;
        do { 
          MatVectProduct< T_Scalar >(A, X, Y); 
          VecAYPX(Y, 1., _rhs.getPetsc()); 
          VecWAXPY(W, -1., X, Y);
          VecCopy(Y,X);

          VecNorm(W, NORM_2, &norm);
          _runIterationOperations(i, norm);
          i++;
        } while(_relativeResidual.back() > tolerance && i < iterMax);
        VecDestroy(&W);

      }
      else if(solver == "gmres") { 
        _IA = true;
        KSP ksp;
        PC pc;
        KSPCreate(PETSC_COMM_SELF, &ksp);
        KSPSetFromOptions(ksp);
        KSPSetOperators(ksp, A, A);
        KSPSetType(ksp, "gmres");
        KSPMonitorSet(ksp, kspPrint< T_Scalar >, this, PETSC_NULL);
        KSPSetTolerances(ksp, tolerance, PETSC_DEFAULT, PETSC_DEFAULT, iterMax);
        KSPGetPC(ksp, &pc);
        PCSetType(pc, PCNONE);
        KSPGMRESSetRestart(ksp, 10000);
        KSPSolve(ksp, _rhs.getPetsc(), Y);
      }

      // ******************************************************
      // Final solution
      // ******************************************************
      // Gather
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          _volume[idom]->removeSystem();
          _volume[idom]->initSystem();
          for(auto it = _volume[idom]->begin(); it != _volume[idom]->end(); ++it) {
            if((*it)->isBilinear()) {
              (*it)->activate();
            }
          }
        }  
      }

      _physicalCommutator = true;
      _artificialCommutator = true;
      
      PetscScalar *array;
      VecGetArray(Y, &array);
      
      unsigned int pos=0;
      verbose = gmshfem::common::Options::instance()->verbose;
      gmshfem::common::Options::instance()->verbose = 2;
      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          _volume[idom]->pre();
        }
        for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
          for(auto itTerm = it->second->begin(); itTerm != it->second->end(); ++itTerm) {
            if((*itTerm)->isBilinear()) {
                 (*itTerm)->activate();
            }
          } 

          for(unsigned int i = 0; i < _interfaceFields.size(); ++i) {
            if(_interfaceFields[i]->isDefined(idom, it->first)) {
                unsigned int size = (*_interfaceFields[i])(idom, it->first).size();
                gmshfem::algebra::Vector< std::complex< double > > vector(std::vector< T_Scalar >(&array[pos], &array[pos + size]));
                (*_interfaceFields[i])(idom, it->first).setVector(vector);
                pos += size;
            }  
          }
        }             
      }

      gmshfem::common::Options::instance()->verbose = verbose;
      VecRestoreArray(Y, &array);
      verbose = gmshfem::common::Options::instance()->verbose;
      gmshfem::common::Options::instance()->verbose = 2; 
      // SolveVolumePDE:
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          _volume[idom]->assemble();
          _volume[idom]->solve();
        }
      }
      gmshfem::common::Options::instance()->verbose = verbose;

      MatDestroy(&A);
      VecDestroy(&X);
      VecDestroy(&Y);

      time.tock();
      if ( MPI_Rank == 0 ) {
        gmshfem::msg::info << "Solve in " << time << "s" << gmshfem::msg::endl;
      }

      return time;
    }

    template< class T_Scalar >
    gmshfem::algebra::MatrixCCS< T_Scalar > Formulation< T_Scalar >::computeMatrix()
    {
      Mat A;
      Vec X, Y;

      VecDuplicate(_rhs.getPetsc(), &X);
      VecDuplicate(_rhs.getPetsc(), &Y);

      MatCreateShell(PETSC_COMM_SELF, _rhs.size(), _rhs.size(), _rhs.size(), _rhs.size(), this, &A);
      MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProduct< T_Scalar >);

      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->removeSystem();
        _volume[idom]->initSystem();
      }

      _physicalCommutator = false;
      _artificialCommutator = true;

      int verbose = gmshfem::common::Options::instance()->verbose;
      gmshfem::common::Options::instance()->verbose = 2;
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        _volume[idom]->pre();
      }
      gmshfem::common::Options::instance()->verbose = verbose;

      _IA = true;

      gmshfem::algebra::Vector< std::complex< double > > vec(_rhs.size());
      std::vector< PetscInt > aiVector(_rhs.size());
      for(unsigned int i = 0; i < _rhs.size(); ++i) {
        aiVector[i] = i;
      }
      std::vector< T_Scalar > aVector(_rhs.size());

      std::vector< unsigned int > aj(_rhs.size() + 1, 0);
      std::vector< unsigned int > ai;
      ai.reserve(_rhs.size());
      std::vector< T_Scalar > a;
      a.reserve(_rhs.size());
      for(unsigned int i = 0; i < _rhs.size(); ++i) {
        gmshfem::msg::info << "Column number " << i << " over " << _rhs.size() << "." << gmshfem::msg::endl;
        vec[i] = 1.;
        vec.removePetsc();
        MatVectProduct< T_Scalar >(A, vec.getPetsc(), Y);
        VecGetValues(Y, _rhs.size(), &aiVector[0], &aVector[0]);
        aj[i + 1] = aj[i];
        for(unsigned int j = 0; j < aVector.size(); ++j) {
          if(aVector[j] != 0) {
            aj[i + 1]++;
            ai.push_back(j);
            a.push_back(aVector[j]);
          }
        }
        ai.reserve(aj.size() + _rhs.size());
        a.reserve(a.size() + _rhs.size());
        vec[i] = 0.;
      }

      gmshfem::algebra::MatrixCCS< std::complex< double > > mat(std::move(ai), std::move(aj), std::move(a));
      return mat;
    }

    template< class T_Scalar >
    const gmshfem::algebra::Vector< T_Scalar > &Formulation< T_Scalar >::getRHS() const
    {
      return _rhs;
    }

    template< class T_Scalar >
    std::vector< gmshfem::scalar::Precision< T_Scalar > > Formulation< T_Scalar >::absoluteResidual() const
    {
      return _absoluteResidual;
    }

    template< class T_Scalar >
    std::vector< gmshfem::scalar::Precision< T_Scalar > > Formulation< T_Scalar >::relativeResidual() const
    {
      return _relativeResidual;
    }

    template< class T_Scalar >
    static int MatVectProduct(Mat A, Vec X, Vec Y)
    {

      int MPI_rank; int MPI_size;
      unsigned int MPI_Rank; unsigned int MPI_Size;
      MPI_Comm_size(MPI_COMM_WORLD, &MPI_size);
      MPI_Comm_rank(MPI_COMM_WORLD, &MPI_rank); 
      MPI_Rank = (unsigned int) MPI_rank;
      MPI_Size = (unsigned int) MPI_size;

      Formulation< T_Scalar > *formulation;
      MatShellGetContext(A, (void **)&formulation);
      
      const PetscScalar *array;
      VecGetArrayRead(X, &array);
      unsigned int pos=0;
      // each proc extracts and reads its local values
      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
          for(unsigned int i = 0; i < formulation->_interfaceFields.size(); ++i) {
            if(formulation->_interfaceFields[i]->isDefined(idom, it->first)) {
                unsigned int size = (*formulation->_interfaceFields[i])(idom, it->first).size();
                gmshfem::algebra::Vector< std::complex< double > > vector(std::vector< T_Scalar >(&array[pos], &array[pos + size]));
                (*formulation->_interfaceFields[i])(idom, it->first).setVector(vector);
                pos += size;
            }
          }
        }
      }
      VecRestoreArrayRead(X, &array);
      
      int verbose = gmshfem::common::Options::instance()->verbose;
      gmshfem::common::Options::instance()->verbose = 2;
      // SolveVolumePDE
      for(unsigned int idom = 0; idom < formulation->_volume.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          formulation->_volume[idom]->setRHSToZero();
          formulation->_volume[idom]->assemble();
        }
      }

      for(unsigned int idom = 0; idom < formulation->_volume.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          formulation->_volume[idom]->solve(true);
        }
      } 

      // SolveSurfacePDE
      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
            it->second->setRHSToZero();
            it->second->assemble();
          } 
        }  
      }

      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
            it->second->solve(true);
          } 
        }  
      }
      gmshfem::common::Options::instance()->verbose = verbose;

      gmshfem::algebra::Vector< std::complex< double > > gTot_local;
      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        if ( idom % MPI_Size == MPI_Rank ) {
          for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
            for(unsigned int i = 0; i < formulation->_interfaceFields.size(); ++i) {
              if(formulation->_interfaceFields[i]->isDefined(idom, it->first)) {
                gmshfem::algebra::Vector< std::complex< double > > vector;
                (*formulation->_interfaceFields[i])(idom, it->first).getVector(vector);
                gTot_local.concatenate(vector);
              }
            }
          }
        }
      }
 
      // MPI operations
      formulation->_rhs_local_size = gTot_local.size();
	    std::vector<int> displs(MPI_Size); 
	    std::vector<int> recvcounts(MPI_Size);
	    int Global_Length = 0;
	    displs[0] = 0;
	    
      // All processors get the local sub-problem size in recvcounts
      MPI_Allgather(&formulation->_rhs_local_size, 1, MPI_INT, &recvcounts[0], 1, MPI_INT, MPI_COMM_WORLD);
	    for ( unsigned int i = 1 ; i < MPI_Size ; ++i) {
	      displs[i] = displs[i-1] + recvcounts[i-1];
	    }
	   
	    for ( unsigned int j = 0; j < recvcounts.size(); ++j ) {
	      Global_Length += recvcounts[j];
	    }

      gmshfem::algebra::Vector< std::complex< double > > gTot(Global_Length);
	    MPI_Allgatherv(&gTot_local[0], gTot_local.size(), MPI_DOUBLE_COMPLEX, &gTot[0], &recvcounts[0], &displs[0], MPI_DOUBLE_COMPLEX, MPI_COMM_WORLD);
      // end MPI operations

      VecCopy(gTot.getPetsc(), Y);
      if(formulation->_IA) {
        VecAYPX(Y, -1., X);
      }

      PetscFunctionReturn(0);
    }

    template< class T_Scalar >
    static int kspPrint(KSP ksp, int it, double rnorm, void *mctx)
    {
      Formulation< T_Scalar > *formulation = static_cast< Formulation< T_Scalar > * >(mctx);
      formulation->_runIterationOperations(it, rnorm);
      return 0;
    }

      template class Formulation< std::complex< double > >;
    //template class Formulation< std::complex< float > >;
    //template class Formulation< double >;
    //template class Formulation< float >;


  } // namespace problem


} // namespace gmshddm
