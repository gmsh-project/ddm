// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "MPIInterface.h"

#include "Options.h"
#include "gmshddmDefines.h"

#include <gmshfem/Message.h>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace gmshddm
{


  namespace mpi
  {


    unsigned int getMPISize()
    {
#ifdef HAVE_MPI
      int MPI_size;
      unsigned int MPI_Size;
      MPI_Comm_size(MPI_COMM_WORLD, &MPI_size);
      MPI_Size = (unsigned int)MPI_size;
      return MPI_Size;
#else
      return 1;
#endif
    }

    unsigned int getMPIRank()
    {
#ifdef HAVE_MPI
      int MPI_rank;
      unsigned int MPI_Rank;
      MPI_Comm_rank(MPI_COMM_WORLD, &MPI_rank);
      MPI_Rank = (unsigned int)MPI_rank;
      return MPI_Rank;
#else
      return 0;
#endif
    }

    namespace
    {
      // GROUPED: contiguous blocks, the first nDom % size ranks own one more subdomain
      unsigned int s_groupedNumberOfSubdomains(const unsigned int nDom)
      {
        if(nDom == 0) {
          throw gmshfem::common::Exception("ProcessAffinity::GROUPED needs the number of subdomains: build the domain::Subdomain (or domain::Interface) first, set gmshddm::common::Options::instance()->nDom, or use -affinity 1");
        }
        return nDom;
      }
    } // namespace

    bool isItMySubdomain(const unsigned int iDom)
    {
      return isItMySubdomain(iDom, common::Options::instance()->nDom);
    }

    bool isItMySubdomain(const unsigned int iDom, const unsigned int nDom)
    {
      return rankOfSubdomain(iDom, nDom) == getMPIRank();
    }

    unsigned int rankOfSubdomain(const unsigned int iDom)
    {
      return rankOfSubdomain(iDom, common::Options::instance()->nDom);
    }

    unsigned int rankOfSubdomain(const unsigned int iDom, const unsigned int nDom)
    {
      if(common::Options::instance()->processAffinity == problem::ProcessAffinity::ABCABC) {
        return iDom % getMPISize();
      }
      else if(common::Options::instance()->processAffinity == problem::ProcessAffinity::AABBCC) {
        return iDom / 2 % getMPISize();
      }
      else if(common::Options::instance()->processAffinity == problem::ProcessAffinity::GROUPED) {
        if(getMPISize() == 1) return 0;
        const unsigned int n = s_groupedNumberOfSubdomains(nDom);
        if(iDom >= n) {
          throw gmshfem::common::Exception("Subdomain " + std::to_string(iDom) + " does not exist (" + std::to_string(n) + " subdomains)");
        }
        const unsigned int domPerRank = n / getMPISize();
        const unsigned int rest = n % getMPISize();
        if(iDom < (domPerRank + 1) * rest) {
          return iDom / (domPerRank + 1);
        }
        return (iDom - rest * (domPerRank + 1)) / domPerRank + rest;
      }
      return 0;
    }

    void barrier()
    {
#ifdef HAVE_MPI
      MPI_Barrier(MPI_COMM_WORLD);
#endif
    }


  } // namespace mpi


} // namespace gmshddm
