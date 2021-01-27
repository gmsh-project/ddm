#include "Formulation.h"

#include "GmshDdm.h"
#include "petscsys.h" // initialize and finalize MPI automatically, #include "mpi.h"

#include "petsc.h"

#include <gmshfem/CSVio.h>
#include <gmshfem/Dof.h>
#include <gmshfem/Message.h>
#include <gmshfem/Vector.h>

using namespace gmshddm::common;

namespace gmshddm
{


  namespace problem
  {


    template< class T_Scalar >
    Formulation< T_Scalar >::Formulation(const std::string &name, const std::vector< std::vector< unsigned int > > &topology) :
      _name(name), _volume(), _surface(topology.size()), _interfaceFields(), _interfaceEdgeNumMapping(), _rhs(), _absoluteResidual(), _relativeResidual(), _physicalCommutator(false), _artificialCommutator(false), _IA(false)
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
      _name(name), _volume(volume), _surface(surface), _interfaceFields(), _interfaceEdgeNumMapping(), _rhs(), _absoluteResidual(), _relativeResidual(), _physicalCommutator(false), _artificialCommutator(false), _IA(false)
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

      unsigned int MPI_Rank = gmshddm::common::getRank_MPI();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Iteration " << iteration << ": absolute residual = " << _absoluteResidual.back() << ", relative residual = " << _relativeResidual.back() << gmshfem::msg::endl;
      }
    }
    
    template< class T_Scalar >
    gmshfem::algebra::Vector< std::complex< double > > Formulation< T_Scalar >::_sortDofValues(const gmshfem::algebra::Vector< std::complex< double > > &vector, const unsigned int fieldTag)
    {
      auto it = _interfaceEdgeNumMapping.find(fieldTag);
      if(it == _interfaceEdgeNumMapping.end()) {
        gmshfem::msg::debug << "There is any mapping for the field tagged '" << fieldTag << "'" << gmshfem::msg::endl;
        return vector;
      }
      gmshfem::algebra::Vector< std::complex< double > > newVector(vector.size());
#pragma omp parallel for
      for(unsigned int i = 0; i < vector.size(); ++i) {
        newVector[i] = vector[it->second[i]];
      }
      return newVector;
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

      // Initialize MPI variables
      const unsigned int MPI_Rank = gmshddm::common::getRank_MPI();
      const unsigned int MPI_Size = gmshddm::common::getSize_MPI();

      if(MPI_Rank == 0) {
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
        if(idom % MPI_Size == MPI_Rank) { // local volume pre-pro only works with first order FEM basis
          _volume[idom]->pre();
        }
      }

      // MPI info
      MPI_Status status;
      MPI_Request requestSend;
      MPI_Request requestRecv;
      // Create MPI structure
      MPI_Aint struct_data[5] = {offsetof(gmshfem::dofs::RawDof, numType),
                                 offsetof(gmshfem::dofs::RawDof, entity),
                                 offsetof(gmshfem::dofs::RawDof, numDof),
                                 offsetof(gmshfem::dofs::RawDof, assembleType),
                                 offsetof(gmshfem::dofs::RawDof, coordinates)};
      int block_lengths[5] = {1, 1, 1, 1, 3};
      MPI_Datatype types[5] = {MPI_INT, MPI_INT, MPI_INT, MPI_INT, MPI_FLOAT};

      // Commit the new datatype
      MPI_Datatype MPI_DOF;
      MPI_Type_create_struct(5, block_lengths, struct_data, types, &MPI_DOF);
      MPI_Type_commit(&MPI_DOF);

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
            it->second->pre();
            if(MPI_Size != 1) { // get and set local surfacic pre-pro
              for(unsigned int iField = 0; iField < _interfaceFields.size(); ++iField) {
                std::vector< gmshfem::dofs::RawDof > dofsToExch, dofsToExchNeighbor;
                std::vector< int > allEdgeNum, allEdgeNumNeighbor;
                // get dofs info
                (*_interfaceFields[iField])(idom, it->first).getAllDofVector(dofsToExch);
                // build the interface map
                gmshfem::domain::Domain domain = (*_interfaceFields[iField])(idom, it->first).domain();
                for(auto itEntity = domain.cbegin(); itEntity != domain.cend(); ++itEntity) {
                  // edge case
                  std::vector< int > elementTypes;
                  gmsh::model::mesh::getElementTypes(elementTypes, itEntity->first, itEntity->second);
                  for(unsigned int iElementType = 0; iElementType < elementTypes.size(); ++iElementType) {
                    std::vector< std::size_t > edgeNodes;
                    std::vector< int > edgeNodesInt, edgeNum;
                    gmsh::model::mesh::getElementEdgeNodes(elementTypes[iElementType], edgeNodes, itEntity->second, true);
                    edgeNodesInt.reserve(edgeNodes.size());
                    // can be removed with a better Gmsh API ;)
                    for(unsigned int i = 0; i < edgeNodes.size(); ++i) {
                      edgeNodesInt.push_back(edgeNodes[i]);
                    }
                    gmsh::model::mesh::getEdgeNumber(edgeNodesInt, edgeNum);
                    allEdgeNum.reserve(allEdgeNum.size() + edgeNum.size());
                    for(unsigned int i = 0; i < edgeNum.size(); ++i) {
                      allEdgeNum.push_back(edgeNum[i]);
                    }
                  }
                }
                // Send and recv to/from neighbours
                allEdgeNumNeighbor.resize(allEdgeNum.size());
                MPI_Isend(&allEdgeNum[0], allEdgeNum.size(), MPI_INT, it->first % MPI_Size, (*_interfaceFields[iField])(idom, it->first).tag(), MPI_COMM_WORLD, &requestSend);
                MPI_Irecv(&allEdgeNumNeighbor[0], allEdgeNumNeighbor.size(), MPI_INT, it->first % MPI_Size, (*_interfaceFields[iField])(it->first, idom).tag(), MPI_COMM_WORLD, &requestRecv);
                MPI_Wait(&requestSend, &status);
                MPI_Wait(&requestRecv, &status);
                dofsToExchNeighbor.resize(dofsToExch.size());
                MPI_Isend(&dofsToExch[0], dofsToExch.size(), MPI_DOF, it->first % MPI_Size, (*_interfaceFields[iField])(idom, it->first).tag(), MPI_COMM_WORLD, &requestSend);
                MPI_Irecv(&dofsToExchNeighbor[0], dofsToExchNeighbor.size(), MPI_DOF, it->first % MPI_Size, (*_interfaceFields[iField])(it->first, idom).tag(), MPI_COMM_WORLD, &requestRecv);
                MPI_Wait(&requestSend, &status);
                MPI_Wait(&requestRecv, &status);
                
                // set dofs to the associated field
#pragma omp parallel for
                for(unsigned int i = 0; i < dofsToExch.size(); ++i) {
                  dofsToExch[i].numType -= GMSHFEM_DOF_FIELD_OFFSET * (*_interfaceFields[iField])(idom, it->first).tag();
                  dofsToExch[i].numType += GMSHFEM_DOF_FIELD_OFFSET * (*_interfaceFields[iField])(it->first, idom).tag();
                }
                (*_interfaceFields[iField])(it->first, idom).setAllDofVector(dofsToExch);
                (*_interfaceFields[iField])(it->first, idom).getAllDofVector(dofsToExch);
                // build the map
                std::unordered_map< unsigned int, unsigned int > edgeToEdge;
                edgeToEdge.reserve(allEdgeNum.size());
                for(unsigned int i = 0; i < allEdgeNum.size(); ++i) {
                  edgeToEdge.insert(std::make_pair(allEdgeNum[i], allEdgeNumNeighbor[i]));
                }
                _interfaceEdgeNumMapping.insert(std::make_pair((*_interfaceFields[iField])(idom, it->first).tag(), std::vector< unsigned int >(dofsToExch.size())));
#pragma omp parallel for
                for(unsigned int i = 0; i < dofsToExch.size(); ++i) {
                  gmshfem::dofs::RawDof neighbor = dofsToExch[i];
                  
                  if(neighbor.numType - GMSHFEM_DOF_FIELD_OFFSET * (*_interfaceFields[iField])(it->first, idom).tag() == 0) { // if the dof is assocated to a node
                    // nothing to do
                  }
                  else { // if the dof is assocated to a edge
                    neighbor.entity = edgeToEdge[neighbor.entity];
                  }
                  // if the dof is assocated to a face ...
                                    
                  auto itFind = std::find_if(dofsToExchNeighbor.begin(), dofsToExchNeighbor.end(), [&](const gmshfem::dofs::RawDof &other){ return neighbor.numType == other.numType && neighbor.entity == other.entity;});
                  if(itFind == dofsToExchNeighbor.end()) {
                    gmshfem::msg::error << "An error occurs. Give up and take coffee!" << gmshfem::msg::endl;
                  }
                  _interfaceEdgeNumMapping[(*_interfaceFields[iField])(idom, it->first).tag()][i] = std::distance(dofsToExchNeighbor.begin(), itFind);
                }
              }
            }
          }
        }
      }

      // Free the MPI_DOF datatype
      MPI_Type_free(&MPI_DOF);

      // Assemble and solve locally on each processor
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          _volume[idom]->assemble();
          _volume[idom]->solve();
        }
      }

      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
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
        if(idom % MPI_Size == MPI_Rank) {
          for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
            it->second->solve();
          }
        }
      }

      gmshfem::common::Options::instance()->verbose = verbose;
      // get the local interface unknowns for each processor
      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
            for(unsigned int i = 0; i < _interfaceFields.size(); ++i) {
              if(_interfaceFields[i]->isDefined(idom, it->first)) {
                gmshfem::algebra::Vector< T_Scalar > g_ij;
                (*_interfaceFields[i])(idom, it->first).getAllVector(g_ij, gmshfem::dofs::RawOrder::Hash);
                // concatenate the local unknowns g_ij of the current process and set it in the rhs for the iterative solver
                _rhs.concatenate(g_ij);
              }
            }
          }
        }
      }

      time.tock();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Pre-process in " << time << "s" << gmshfem::msg::endl;
      }
      return time;
    }

    template< class T_Scalar >
    gmshfem::common::Timer Formulation< T_Scalar >::solve(const std::string &solver, const double tolerance, const int iterMax)
    {
      gmshfem::common::Timer time;
      time.tick();

      unsigned int MPI_Rank = gmshddm::common::getRank_MPI();
      unsigned int MPI_Size = gmshddm::common::getSize_MPI();

      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Solve " << _name << gmshfem::msg::endl;
      }

      // ******************************************************
      // Iterative solver
      // ******************************************************

      // PETSc
      Mat A;
      Vec X, Y, RHS;

      // local size per proc and global size
      PetscInt locSize = _rhs.size();
      PetscInt globSize;

      // Create Petsc distributed vector - let Petsc compute the global vector size
      VecCreateMPI(PETSC_COMM_WORLD, locSize, PETSC_DETERMINE, &RHS);
      VecCopy(_rhs.getPetsc(), RHS);
      VecGetSize(RHS, &globSize);
      
      VecDuplicate(RHS, &X); // current iterate
      VecDuplicate(RHS, &Y); // new iterate

      MatCreateShell(PETSC_COMM_WORLD, locSize, locSize, globSize, globSize, this, &A);
      MatShellSetOperation(A, MATOP_MULT, (void (*)(void)) & MatVectProduct< T_Scalar >);

      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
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
        if(idom % MPI_Size == MPI_Rank) {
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
        if(MPI_Rank == 0) {
          gmshfem::msg::info << "enter jacobi solver" << gmshfem::msg::endl;
        }
        _IA = false;
        Vec W; // residual
        VecDuplicate(RHS, &W);

        VecSet(X, 0.);
        PetscReal norm = 1;
        int i = 0;
        do { // jacobi
          MatVectProduct< T_Scalar >(A, X, Y);
          VecAYPX(Y, 1., RHS);
          VecWAXPY(W, -1., X, Y);
          VecCopy(Y, X);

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
        KSPCreate(PETSC_COMM_WORLD, &ksp);
        KSPSetFromOptions(ksp);
        KSPSetOperators(ksp, A, A);
        KSPSetType(ksp, "gmres");
        KSPMonitorSet(ksp, kspPrint< T_Scalar >, this, PETSC_NULL);
        KSPSetTolerances(ksp, tolerance, PETSC_DEFAULT, PETSC_DEFAULT, iterMax);
        KSPGetPC(ksp, &pc);
        PCSetType(pc, PCNONE);
        KSPGMRESSetRestart(ksp, 10000);
        KSPSolve(ksp, RHS, Y);
      }

      // ******************************************************
      // Final solution
      // ******************************************************
      for(unsigned int idom = 0; idom < _volume.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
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

      unsigned int pos = 0;
      MPI_Status status;
      MPI_Request requestSend;
      MPI_Request requestRecv;

      verbose = gmshfem::common::Options::instance()->verbose;
      gmshfem::common::Options::instance()->verbose = 2;
      for(unsigned int idom = 0; idom < _surface.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          _volume[idom]->pre();
          for(auto it = _surface[idom].begin(); it != _surface[idom].end(); ++it) {
            for(auto itTerm = it->second->begin(); itTerm != it->second->end(); ++itTerm) {
              if((*itTerm)->isBilinear()) {
                (*itTerm)->activate();
              }
            }

            for(unsigned int i = 0; i < _interfaceFields.size(); ++i) {
              if(_interfaceFields[i]->isDefined(idom, it->first)) {
                unsigned int size = (*_interfaceFields[i])(idom, it->first).numberOfDofs();
                gmshfem::algebra::Vector< std::complex< double > > g_ij(std::vector< T_Scalar >(&array[pos], &array[pos + size]));
                gmshfem::algebra::Vector< std::complex< double > > g_ji(g_ij);
                (*_interfaceFields[i])(idom, it->first).setAllVector(g_ij, gmshfem::dofs::RawOrder::Hash);
                // exchange info from the last iteration
                if(MPI_Size != 1) {
                  MPI_Isend(&g_ij[0], g_ij.size(), MPI_C_DOUBLE_COMPLEX, it->first % MPI_Size, (*_interfaceFields[i])(idom, it->first).tag(), MPI_COMM_WORLD, &requestSend);
                  MPI_Irecv(&g_ji[0], g_ji.size(), MPI_C_DOUBLE_COMPLEX, it->first % MPI_Size, (*_interfaceFields[i])(it->first, idom).tag(), MPI_COMM_WORLD, &requestRecv);
                  MPI_Wait(&requestSend, &status);
                  MPI_Wait(&requestRecv, &status);
                  (*_interfaceFields[i])(it->first, idom).setAllVector(_sortDofValues(g_ji, (*_interfaceFields[i])(idom, it->first).tag()), gmshfem::dofs::RawOrder::Hash);
                }
                pos += size;
              }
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
        if(idom % MPI_Size == MPI_Rank) {
          _volume[idom]->assemble();
          _volume[idom]->solve();
        }
      }
      gmshfem::common::Options::instance()->verbose = verbose;

      MatDestroy(&A);
      VecDestroy(&X);
      VecDestroy(&Y);
      VecDestroy(&RHS);

      time.tock();
      if(MPI_Rank == 0) {
        gmshfem::msg::info << "Solved in " << time << "s" << gmshfem::msg::endl;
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
      const unsigned int MPI_Rank = gmshddm::common::getRank_MPI();
      const unsigned int MPI_Size = gmshddm::common::getSize_MPI();

      Formulation< T_Scalar > *formulation;
      MatShellGetContext(A, (void **)&formulation);

      // MPI info
      MPI_Status status;
      MPI_Request requestSend;
      MPI_Request requestRecv;

      const PetscScalar *array;
      VecGetArrayRead(X, &array);
      
      unsigned int pos = 0;
      // each process extracts and reads its local values from the current Petsc vector
      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
            for(unsigned int i = 0; i < formulation->_interfaceFields.size(); ++i) {
              if(formulation->_interfaceFields[i]->isDefined(idom, it->first)) {
                unsigned int size = (*formulation->_interfaceFields[i])(idom, it->first).numberOfDofs();
                gmshfem::algebra::Vector< std::complex< double > > g_ij(std::vector< T_Scalar >(&array[pos], &array[pos + size]));
                gmshfem::algebra::Vector< std::complex< double > > g_ji(g_ij);
                // set g_ij into the formulation
                (*formulation->_interfaceFields[i])(idom, it->first).setAllVector(g_ij, gmshfem::dofs::RawOrder::Hash);
                if(MPI_Size != 1) {
                  // send g_ij to connected ranks
                  MPI_Isend(&g_ij[0], g_ij.size(), MPI_C_DOUBLE_COMPLEX, it->first % MPI_Size, (*formulation->_interfaceFields[i])(idom, it->first).tag(), MPI_COMM_WORLD, &requestSend);
                  // receive g_ij from connected ranks
                  MPI_Irecv(&g_ji[0], g_ji.size(), MPI_C_DOUBLE_COMPLEX, it->first % MPI_Size, (*formulation->_interfaceFields[i])(it->first, idom).tag(), MPI_COMM_WORLD, &requestRecv);
                  MPI_Wait(&requestSend, &status);
                  MPI_Wait(&requestRecv, &status);
                  // update g_ji with the received g_ij
                  (*formulation->_interfaceFields[i])(it->first, idom).setAllVector(formulation->_sortDofValues(g_ji, (*formulation->_interfaceFields[i])(idom, it->first).tag()), gmshfem::dofs::RawOrder::Hash);
                }
                pos += size;
              }
            }
          }
        }
      }
      VecRestoreArrayRead(X, &array);
      
//      if(MPI_Rank == 0) {
//        gmshfem::post::save((*static_cast< field::InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[0]))(0, 1), (*static_cast< field::InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[0]))(0, 1).domain(), "g_0_out");
//        gmshfem::post::save((*static_cast< field::InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[0]))(1, 0), (*static_cast< field::InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[0]))(1, 0).domain(), "g_0_in");
//      }
//      else {
//        gmshfem::post::save((*static_cast< field::InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[0]))(1, 0), (*static_cast< field::InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[0]))(1, 0).domain(), "g_1_out");
//        gmshfem::post::save((*static_cast< field::InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[0]))(0, 1), (*static_cast< field::InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 > * >(formulation->_interfaceFields[0]))(0, 1).domain(), "g_1_in");
//      }

      int verbose = gmshfem::common::Options::instance()->verbose;
      gmshfem::common::Options::instance()->verbose = 2;
      // SolveVolumePDE
      for(unsigned int idom = 0; idom < formulation->_volume.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          formulation->_volume[idom]->setRHSToZero();
          formulation->_volume[idom]->assemble();
        }
      }

      for(unsigned int idom = 0; idom < formulation->_volume.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          formulation->_volume[idom]->solve(true);
        }
      }

      // SolveSurfacePDE
      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
            it->second->setRHSToZero();
            it->second->assemble();
          }
        }
      }

      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
            it->second->solve(true);
          }
        }
      }

      gmshfem::common::Options::instance()->verbose = verbose;
      gmshfem::algebra::Vector< T_Scalar > g_local;
      for(unsigned int idom = 0; idom < formulation->_surface.size(); ++idom) {
        if(idom % MPI_Size == MPI_Rank) {
          for(auto it = formulation->_surface[idom].begin(); it != formulation->_surface[idom].end(); ++it) {
            for(unsigned int i = 0; i < formulation->_interfaceFields.size(); ++i) {
              if(formulation->_interfaceFields[i]->isDefined(idom, it->first)) {
                gmshfem::algebra::Vector< std::complex< double > > g_ij;
                // get the solved g_ij
                (*formulation->_interfaceFields[i])(idom, it->first).getAllVector(g_ij, gmshfem::dofs::RawOrder::Hash);
                // concatenate to get one vector per process
                g_local.concatenate(g_ij);
              }
            }
          }
        }
      }

      VecCopy(g_local.getPetsc(), Y);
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
