// ***********************************
// Field operators for vector function
// ***********************************

#include "VolumeFieldNode.h"

namespace Functions {


  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree1 > grad(const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field)
  {
    return Function< T_Scalar, Degree::Degree1 >(new VolumeFieldNode< Grad< T_Scalar > >(&field));
  }


}
