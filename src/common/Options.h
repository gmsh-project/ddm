// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_OPTIONS
#define H_GMSHDDM_OPTIONS

#include "gmshddmDefines.h"
#include "optionsEnums.h"

#include <string>

namespace gmshfem::domain
{
  class GeometricObject;
}

namespace gmshddm
{


  namespace common
  {


    // Singleton
    class Options
    {
     private:
      static Options *_instance;

     protected:
      Options();
      ~Options();
      Options(const Options &other) = delete;
      Options(Options &&other) = delete;

      Options &operator=(const Options &other) = delete;
      Options &operator=(Options &&other) = delete;

      void _setDefault();

     public:
      bool memory;
      problem::ProcessAffinity processAffinity;
      unsigned int nDom;
      unsigned int dofPoolSize; // dofs allocated at once by each subdomain / interface field (0: estimated per field)

     public:
      static Options *instance();
      static void destroy();
    };

    // Pool size of a field of order 'degree' on 'domain': Options::dofPoolSize if set, otherwise a rough dof count
    unsigned int dofPoolSize(const gmshfem::domain::GeometricObject &domain, const unsigned int degree);


  } // namespace common


} // namespace gmshddm

#endif // H_GMSHDDM_OPTIONS
