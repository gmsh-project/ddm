#include "DDMFormulation.h"

namespace Problem
{


  template< class T_Scalar >
  DDMFormulation< T_Scalar >::DDMFormulation(const Topology::Graph< Scalar::Precision< T_Scalar > > &graph) :
    _graph(graph), _resolution("DDM"), _volume("volume", _resolution), _surface("surface", _resolution)
  {
  
  }
  
  template< class T_Scalar >
  DDMFormulation< T_Scalar >::~DDMFormulation()
  {
  }


} // namespace Problem

