// ***********************************
// Field operators for scalar function
// ***********************************

#include "VolumeFieldNode.h"

namespace Functions {
 
 
  // Binary overload
  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator+(const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a, const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field)
  {
    return a + Function< T_Scalar, Degree::Degree0 >(new VolumeFieldNode< None< T_Scalar, Degree::Degree0 > >(&field));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator-(const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a, const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field)
  {
    return a - Function< T_Scalar, Degree::Degree0 >(new VolumeFieldNode< None< T_Scalar, Degree::Degree0 > >(&field));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator*(const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a, const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field)
  {
    return a * Function< T_Scalar, Degree::Degree0 >(new VolumeFieldNode< None< T_Scalar, Degree::Degree0 > >(&field));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator/(const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a, const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field)
  {
    return a / Function< T_Scalar, Degree::Degree0 >(new VolumeFieldNode< None< T_Scalar, Degree::Degree0 > >(&field));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator+(const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field, const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a)
  {
    return Function< T_Scalar, Degree::Degree0 >(new VolumeFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)) + a;
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator-(const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field, const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a)
  {
    return Function< T_Scalar, Degree::Degree0 >(new VolumeFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)) - a;
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator*(const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field, const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a)
  {
    return Function< T_Scalar, Degree::Degree0 >(new VolumeFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)) * a;
  }

  // Unary overload
  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator-(const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field)
  {
    return -(Function< T_Scalar, Degree::Degree0 >(new VolumeFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator+(const Fields::VolumeField< T_Scalar, Fields::Form::Form0 > &field)
  {
    return +(Function< T_Scalar, Degree::Degree0 >(new VolumeFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)));
  }


}
