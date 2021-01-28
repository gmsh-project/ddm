#ifndef H_GMSHDDM_MPIINTERFACE
#define H_GMSHDDM_MPIINTERFACE

#include "gmshddmDefines.h"

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace gmshddm
{


  namespace mpi
  {


    unsigned int getMPISize();
    unsigned int getMPIRank();
    bool isItMySubdomain(const unsigned int iDom);
    unsigned int rankOfSubdomain(const unsigned int iDom);
    

  } // namespace mpi


} // namespace gmshddm

#endif // H_GMSHDDM_MPIINTERFACE
