// GmshDDM - Copyright (C) 2024, B.Martin, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Formulation.h"
#include "Solvers.h"

#include "GmshDdm.h"
#include "MPIInterface.h"
#include "Options.h"
#include "gmshddmDefines.h"
#include "resources.h"

#include <gmshfem/CSVio.h>
#include <gmshfem/Dof.h>
#include <gmshfem/Message.h>
#include <gmshfem/Vector.h>
#include <gmshfem/VectorFactory.h>

#include <regex>
#include <CSVio.h>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef HAVE_PETSC
#include <petsc.h>
#endif

namespace gmshddm
{
  namespace problem
  {

    template< class T_Scalar >
    gmshfem::algebra::MatrixCRS< T_Scalar > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< T_Scalar > &mat, const std::set<unsigned long long>& interfaceDofs) {
        Mat result;
        size_t size = mat.ai().size() - 1;

        std::vector<unsigned long long> ai(size+1), aj;
        std::vector<T_Scalar> av;

        size_t counter = 0;
        for (size_t i = 0; i < size; i++) {
            ai[i] = counter;
            for (size_t jj = mat.ai()[i]; jj < mat.ai()[i+1]; jj++) {
                size_t j = mat.aj()[jj];
                if (interfaceDofs.find(j) != interfaceDofs.end()) {
                    aj.push_back(j);
                    av.push_back(mat.a()[jj]);
                    counter++;
                }
            }
        }
        // Add a dummy value to ensure correct number of columns
        if (aj.back() != size-1) {
            aj.push_back(size-1);
            av.push_back(0);
            counter++;
        }
        ai[size] = counter;
        gmshfem::msg::print << "Sparsified matrix of size " << size  << " has " << ai[size] << " non-zero entries instead of " << mat.numberOfNonZero() << gmshfem::msg::endl;
        return gmshfem::algebra::MatrixCRS< T_Scalar >(std::move(ai), std::move(aj), std::move(av));
    }

    template gmshfem::algebra::MatrixCRS< std::complex<float> > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< std::complex<float> > &mat, const std::set<unsigned long long>& interfaceDofs);
    template gmshfem::algebra::MatrixCRS< std::complex<double> > sparsifyMatForRhs(const gmshfem::algebra::MatrixCRS< std::complex<double> > &mat, const std::set<unsigned long long>& interfaceDofs);

  }
} // namespace gmshddm