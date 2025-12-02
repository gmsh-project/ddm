#include "FormulationAPI.h"
#include "MPIInterface.h"

#include <petscksp.h>
#include <petscmat.h>

using namespace gmshddm;

template< typename T_Scalar >
void gmshddm::problem::FormulationMultiFieldPetsc< T_Scalar >::clear()
{
  for(auto &[idom, mat] : this->_data) {
    MatDestroy(&mat);
  }
  this->_data.clear();
}

template< typename T_Scalar >
gmshddm::problem::FormulationMultiFieldPetsc< T_Scalar >::~FormulationMultiFieldPetsc()
{
  clear();
}

template< typename T_Scalar >
gmshddm::problem::FormulationMultiFieldPetsc< T_Scalar >::FormulationMultiFieldPetsc(FormulationMultiFieldPetsc &&other)
{
  clear();
  this->_numRHS = other._numRHS;
  this->_data = std::move(other._data);
}

template< typename T_Scalar >
gmshddm::problem::FormulationMultiFieldPetsc< T_Scalar > &gmshddm::problem::FormulationMultiFieldPetsc< T_Scalar >::operator=(FormulationMultiFieldPetsc &&other)
{
  if(this != &other) {
    clear();
    this->_numRHS = other._numRHS;
    this->_data = std::move(other._data);
  }
  return *this;
}

template< typename T_Scalar >
gmshddm::problem::FormulationMultiFieldPetsc< T_Scalar >::FormulationMultiFieldPetsc(gmshddm::problem::Formulation< T_Scalar > &formulation, size_t numRHS) : _numRHS(numRHS)
{
    size_t ndom = formulation.size();
    for (unsigned idom = 0; idom < ndom; ++idom) {
        if (!mpi::isItMySubdomain(idom)) continue;

        auto localSize = formulation(idom).getNumberOfUnknownDof();
        Mat datai;
        auto ierr = MatCreateSeqDense(PETSC_COMM_SELF,
                                        localSize,
                                        numRHS,
                                        nullptr,
                                        &datai);
        if (ierr) throw std::runtime_error("Error in MatCreateSeqDense: " + std::to_string(ierr));
        this->_data[idom] = datai;
    }
}

template< typename T_Scalar >
gmshddm::problem::FormulationMultiFieldPetsc< T_Scalar > gmshddm::problem::FormulationMultiFieldPetsc< T_Scalar >::clone() const
{
  auto result = FormulationMultiFieldPetsc< T_Scalar >();
  result._numRHS = this->_numRHS;
  for(const auto &[idom, mat] : this->_data) {
    Mat newMat;
    auto ierr = MatDuplicate(mat, MAT_COPY_VALUES, &newMat);
    if(ierr) throw std::runtime_error("Error in MatDuplicate: " + std::to_string(ierr));
    result._data[idom] = newMat;
  }
  return result;
}


// Instantiate
template class gmshddm::problem::FormulationMultiFieldPetsc<PetscScalar>;