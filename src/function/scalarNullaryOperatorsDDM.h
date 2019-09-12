// *************************************************
// Nullary operators for scalar function used by DDM
// *************************************************

#include "InterfaceNullaryNode.h"
#include "VolumeNullaryNode.h"

template< class T_Scalar >
gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > x(const gmshddm::domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain)
{
  return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new gmshddm::function::InterfaceNullaryNode< gmshddm::function::XInterfaceDomain< T_Scalar > >(gmshddm::function::XInterfaceDomain< T_Scalar >(domain)));
}

template< class T_Scalar >
gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > x(const gmshddm::domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > &domain)
{
  return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new gmshddm::function::VolumeNullaryNode< gmshddm::function::XVolumeDomain< T_Scalar > >(gmshddm::function::XVolumeDomain< T_Scalar >(domain)));
}

template< class T_Scalar >
gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > y(const gmshddm::domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain)
{
  return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new gmshddm::function::InterfaceNullaryNode< gmshddm::function::YInterfaceDomain< T_Scalar > >(gmshddm::function::YInterfaceDomain< T_Scalar >(domain)));
}

template< class T_Scalar >
gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > y(const gmshddm::domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > &domain)
{
  return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new gmshddm::function::VolumeNullaryNode< gmshddm::function::YVolumeDomain< T_Scalar > >(gmshddm::function::YVolumeDomain< T_Scalar >(domain)));
}

template< class T_Scalar >
gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > z(const gmshddm::domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain)
{
  return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new gmshddm::function::InterfaceNullaryNode< gmshddm::function::ZInterfaceDomain< T_Scalar > >(gmshddm::function::ZInterfaceDomain< T_Scalar >(domain)));
}

template< class T_Scalar >
gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 > z(const gmshddm::domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > &domain)
{
  return gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >(new gmshddm::function::VolumeNullaryNode< gmshddm::function::ZVolumeDomain< T_Scalar > >(gmshddm::function::ZVolumeDomain< T_Scalar >(domain)));
}
