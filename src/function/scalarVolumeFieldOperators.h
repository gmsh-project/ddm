// *****************************************
// VolumeField operators for scalar function
// *****************************************

#include "VolumeFieldNode.h"

namespace gmshddm
{


  namespace function
  {
  
  
    // Binary overload
    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > operator+(const typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object &a, const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return a + gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field));
    }

    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > operator-(const typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object &a, const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return a - gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field));
    }

    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > operator*(const typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object &a, const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return a * gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field));
    }

    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > operator/(const typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object &a, const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return a / gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field));
    }

    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > operator+(const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field, const typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object &a)
    {
      return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field)) + a;
    }

    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > operator-(const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field, const typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object &a)
    {
      return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field)) - a;
    }

    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > operator*(const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field, const typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object &a)
    {
      return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field)) * a;
    }

    // Unary overload
    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > operator-(const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return -(gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field)));
    }

    template< class T_Scalar >
    gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > operator+(const field::VolumeField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      return +(gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new VolumeFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field)));
    }


  } // namespace function


} // namespace gmshddm
