// GmshDDM - Copyright (C) 2024, B.Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Formulation.h"
#include "GmshDdm.h"
#include "MPIInterface.h"
#include "Options.h"
#include "Solvers.h"
#include "gmshddmDefines.h"
#include "resources.h"

#include <CSVio.h>
#include <gmshfem/CSVio.h>
#include <gmshfem/Dof.h>
#include <gmshfem/Message.h>
#include <gmshfem/Vector.h>
#include <gmshfem/VectorFactory.h>
#include <regex>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef HAVE_PETSC
#include "SparseMatrixHelpers.h"

#include <petsc.h>
#endif

namespace gmshddm
{
  namespace problem
  {

    template< class T_Scalar >
    gmshfem::algebra::MatrixCRS< T_Scalar > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< T_Scalar > &mat, const std::set< unsigned long long > &interfaceDofs)
    {
      Mat result;
      size_t size = mat.ai().size() - 1;

      std::vector< unsigned long long > ai(size + 1), aj;
      std::vector< T_Scalar > av;

      size_t counter = 0;
      for(size_t i = 0; i < size; i++) {
        ai[i] = counter;
        for(size_t jj = mat.ai()[i]; jj < mat.ai()[i + 1]; jj++) {
          size_t j = mat.aj()[jj];
          if(interfaceDofs.find(j) != interfaceDofs.end()) {
            aj.push_back(j);
            av.push_back(mat.a()[jj]);
            counter++;
          }
        }
      }
      // Add a dummy value to ensure correct number of columns
      if(aj.back() != size - 1) {
        aj.push_back(size - 1);
        av.push_back(0);
        counter++;
      }
      ai[size] = counter;
      gmshfem::msg::info << "Sparsified matrix of size " << size << " has " << ai[size] << " non-zero entries instead of " << mat.numberOfNonZero() << gmshfem::msg::endl;
      return gmshfem::algebra::MatrixCRS< T_Scalar >(std::move(ai), std::move(aj), std::move(av));
    }

    template gmshfem::algebra::MatrixCRS< std::complex< float > > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< std::complex< float > > &mat, const std::set< unsigned long long > &interfaceDofs);
    template gmshfem::algebra::MatrixCRS< std::complex< double > > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< std::complex< double > > &mat, const std::set< unsigned long long > &interfaceDofs);


    template< class T_Scalar >
    Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< T_Scalar > &mat, const std::vector< unsigned long long > &interfaceDofs)
    {

      gmshfem::msg::print << "Received interfaceDofs of size " << interfaceDofs.size() << gmshfem::msg::endl;
      Mat P;
      PetscInt volSize = mat.ai().size() - 1;
      PetscInt interfaceSize = interfaceDofs.size();

      using Position = std::pair< PetscInt, PetscInt >;
      std::vector< Position > positions;
      for(PetscInt k = 0; k < interfaceDofs.size(); ++k) {
        PetscInt i = interfaceDofs[k];
        positions.push_back(std::make_pair(i, k));
      }

      std::sort(positions.begin(), positions.end(), [](const Position &a, const Position &b) { return a.first < b.first; });
      gmshfem::msg::print << "Positions.size() is " << positions.size() << gmshfem::msg::endl;
      std::vector< PetscInt > rows{0}, cols;
      std::vector< PetscScalar > vals;
      PetscInt row = 0;
      for(Position pos : positions) {
        while(row != pos.first) {
          rows.push_back(rows.back());
          row++;
        }
        rows.push_back(rows.back() + 1);
        cols.push_back(pos.second);
        vals.push_back(1);
        row++;
      }
      // Complete rows
        while(row != volSize) {
            rows.push_back(rows.back());
            //cols.push_back(0);
            //vals.push_back(0);
            row++;
        }
      gmshfem::msg::print << "Creating rectangular matrix of size " << volSize << "x" << interfaceSize << gmshfem::msg::endl;
      gmshfem::msg::print << "Arrays sizes: " << rows.size() << " " << cols.size() << " " << vals.size() << gmshfem::msg::endl;


      auto err = MatCreateSeqAIJWithArrays(PETSC_COMM_SELF, volSize, interfaceSize, rows.data(), cols.data(), vals.data(), &P);
      gmshfem::msg::print << "Error message on MatCreateSeqAIJWithArrays is " << err << gmshfem::msg::endl;
      Mat femPetsc = mat.getPetsc();
      Mat AP;
      PetscInt m, n;
      MatGetSize(femPetsc, &m, &n);
      gmshfem::msg::print << "FEM mat size: " << m << "x" << n << gmshfem::msg::endl;
      MatGetSize(P, &m, &n);
      gmshfem::msg::print << "P matrix size: " << m << "x" << n << gmshfem::msg::endl;
      err = MatMatMult(femPetsc, P, MAT_INITIAL_MATRIX, PETSC_DEFAULT, &AP);
      gmshfem::msg::print << "Error message is " << err << gmshfem::msg::endl;
      MatGetSize(AP, &m, &n);
      gmshfem::msg::print << "Rectangular matrix size: " << m << "x" << n << gmshfem::msg::endl;
      //MatView(AP, PETSC_VIEWER_STDOUT_SELF);
      MatDestroy(&P);
      mat.removePetsc();
      return AP;
    }

    template Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< std::complex< float > > &mat, const std::vector< unsigned long long > &interfaceDofs);
    template Mat getRectangularMatForRhs(gmshfem::algebra::MatrixCRS< std::complex< double > > &mat, const std::vector< unsigned long long > &interfaceDofs);
  } // namespace problem
} // namespace gmshddm