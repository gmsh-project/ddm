// *****************************************
// VolumeField operators for vector function
// *****************************************

#include "VolumeFieldNode.h"

namespace gmshddm
{


  namespace function
  {


    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree1 > grad(const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree1 >(new VolumeFieldNode< gmshfem::function::Grad< T_Scalar > >(&field));
    }


  } // namespace function


} // namespace gmshddm
