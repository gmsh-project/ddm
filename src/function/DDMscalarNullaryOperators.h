// *************************************
// Nullary operators for scalar function
// *************************************

template< class T_Scalar >
Function< T_Scalar, Degree::Degree0 > x(const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain)
{
  return Function< T_Scalar, Degree::Degree0 >(new NullaryNode< XInterfaceDomain< T_Scalar, Degree::Degree0 > >(XInterfaceDomain< T_Scalar, Degree::Degree0 >(domain)));
}

template< class T_Scalar >
Function< T_Scalar, Degree::Degree0 > y(const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain)
{
  return Function< T_Scalar, Degree::Degree0 >(new NullaryNode< YInterfaceDomain< T_Scalar, Degree::Degree0 > >(YInterfaceDomain< T_Scalar, Degree::Degree0 >(domain)));
}

template< class T_Scalar >
Function< T_Scalar, Degree::Degree0 > z(const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain)
{
  return Function< T_Scalar, Degree::Degree0 >(new NullaryNode< ZInterfaceDomain< T_Scalar, Degree::Degree0 > >(ZInterfaceDomain< T_Scalar, Degree::Degree0 >(domain)));
}
