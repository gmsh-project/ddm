#ifndef H_DDMFORMULATION
#define H_DDMFORMULATION

#include "Graph.h"

#include "Formulation.h"
#include "Resolution.h"

#include <unordered_set>

namespace Problem
{
  
  
  template< class T_Scalar >
  class DDMFormulation
  {
   private:
    const Topology::Graph< Scalar::Precision< T_Scalar > > *const _graph;
    Problem::Resolution< T_Scalar > _resolution;
    Problem::Formulation< T_Scalar > _volume;
    Problem::Formulation< T_Scalar > _surface;
  
   public:
    DDMFormulation(const Topology::Graph< Scalar::Precision< T_Scalar > > &graph);
    ~DDMFormulation();
  
    void volumeGalerkin(const Functions::ScalarFunction< T_Scalar > &functionI, const Functions::ScalarFunction< T_Scalar > &functionJ, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domain, const std::string &integrationType);
  };


} // namespace Problem


#endif // H_DDMFORMULATION
