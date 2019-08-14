// ***********************************
// Field operators for scalar function
// ***********************************

#include "DDMFieldNode.h"

namespace Functions {
 
 
  // Binary overload
  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator+(const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a, const Fields::DDMFieldInterface< T_Scalar > &field)
  {
    return a + Function< T_Scalar, Degree::Degree0 >(new DDMFieldNode< None< T_Scalar, Degree::Degree0 > >(&field));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator-(const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a, const Fields::DDMFieldInterface< T_Scalar > &field)
  {
    return a - Function< T_Scalar, Degree::Degree0 >(new DDMFieldNode< None< T_Scalar, Degree::Degree0 > >(&field));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator*(const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a, const Fields::DDMFieldInterface< T_Scalar > &field)
  {
    return a * Function< T_Scalar, Degree::Degree0 >(new DDMFieldNode< None< T_Scalar, Degree::Degree0 > >(&field));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator/(const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a, const Fields::DDMFieldInterface< T_Scalar > &field)
  {
    return a / Function< T_Scalar, Degree::Degree0 >(new DDMFieldNode< None< T_Scalar, Degree::Degree0 > >(&field));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator+(const Fields::DDMFieldInterface< T_Scalar > &field, const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a)
  {
    return Function< T_Scalar, Degree::Degree0 >(new DDMFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)) + a;
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator-(const Fields::DDMFieldInterface< T_Scalar > &field, const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a)
  {
    return Function< T_Scalar, Degree::Degree0 >(new DDMFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)) - a;
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator*(const Fields::DDMFieldInterface< T_Scalar > &field, const typename MathObject< T_Scalar, Degree::Degree0 >::Object &a)
  {
    return Function< T_Scalar, Degree::Degree0 >(new DDMFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)) * a;
  }

  // Unary overload
  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator-(const Fields::DDMFieldInterface< T_Scalar > &field)
  {
    return -(Function< T_Scalar, Degree::Degree0 >(new DDMFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)));
  }

  template< class T_Scalar >
  Function< T_Scalar, Degree::Degree0 > operator+(const Fields::DDMFieldInterface< T_Scalar > &field)
  {
    return +(Function< T_Scalar, Degree::Degree0 >(new DDMFieldNode< None< T_Scalar, Degree::Degree0 > >(&field)));
  }


}
