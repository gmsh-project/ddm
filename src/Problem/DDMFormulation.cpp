#include "DDMFormulation.h"

namespace Problem
{


  template< class T_Scalar >
  DDMFormulation< T_Scalar >::DDMFormulation(const Topology::Graph< Scalar::Precision< T_Scalar > > &graph) :
    _graph(&graph), _resolution("DDM"), _volume("volume", _resolution), _surface("surface", _resolution)
  {
  
  }
  
  template< class T_Scalar >
  DDMFormulation< T_Scalar >::~DDMFormulation()
  {
  }
  
  
  template class DDMFormulation< std::complex< double > >;
  template class DDMFormulation< std::complex< float > >;
  template class DDMFormulation< double >;
  template class DDMFormulation< float >;


} // namespace Problem

