#ifndef H_DDMFORMULATION
#define H_DDMFORMULATION

#include "Graph.h"

#include "Formulation.h"
#include "Resolution.h"

#include <vector>
#include <unordered_map>

namespace Problem
{
  
  
  template< class T_Scalar >
  class DDMFormulation
  {
   private:
    const Topology::Graph< Scalar::Precision< T_Scalar > > *const _graph;
    Problem::Resolution< T_Scalar > _resolution;
    std::vector< Problem::Formulation< T_Scalar > > _volume;
    std::vector< std::unordered_map< unsigned int, Problem::Formulation< T_Scalar > > > _surface;
  
   public:
    DDMFormulation(const Topology::Graph< Scalar::Precision< T_Scalar > > &graph);
    ~DDMFormulation();
  
    void volumeGalerkin(const Functions::ScalarFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
  };


} // namespace Problem


#endif // H_DDMFORMULATION
