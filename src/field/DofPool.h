// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_DOFPOOL
#define H_GMSHDDM_DOFPOOL

namespace gmshfem::domain
{
  class GeometricObject;
}

namespace gmshddm
{


  namespace field
  {


    // Pool size of a field of order 'degree' on 'domain': Options::dofPoolSize if set, otherwise a rough dof count
    unsigned int dofPoolSize(const gmshfem::domain::GeometricObject &domain, const unsigned int degree);


  } // namespace field


} // namespace gmshddm

#endif // H_GMSHDDM_DOFPOOL
