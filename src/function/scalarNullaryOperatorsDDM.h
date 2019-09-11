// *************************************************
// Nullary operators for scalar function used by DDM
// *************************************************

#include "InterfaceNullaryNode.h"

template< class T_Scalar >
gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > x(const gmshddm::domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain)
{
  return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new gmshddm::function::InterfaceNullaryNode< gmshddm::function::XInterfaceDomain< T_Scalar > >(gmshddm::function::XInterfaceDomain< T_Scalar >(domain)));
}

template< class T_Scalar >
gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > y(const gmshddm::domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain)
{
  return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new gmshddm::function::InterfaceNullaryNode< gmshddm::function::YInterfaceDomain< T_Scalar > >(gmshddm::function::YInterfaceDomain< T_Scalar >(domain)));
}

template< class T_Scalar >
gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > z(const gmshddm::domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain)
{
  return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new gmshddm::function::InterfaceNullaryNode< gmshddm::function::ZInterfaceDomain< T_Scalar > >(gmshddm::function::ZInterfaceDomain< T_Scalar >(domain)));
}
