#ifndef H_DDMINTERFACEDOMAIN
#define H_DDMINTERFACEDOMAIN

#include "Domain.h"

#include <unordered_map>

namespace Topology {
  template< class T_Scalar >
  class DDMDomain;
}

namespace Topology
{


  template< class T_Scalar >
  class DDMInterfaceDomain
  {
   private:
    std::vector< std::unordered_map< unsigned int, gmshfem::domain::Domain< T_Scalar > > > _domains;
  
   public:
    DDMInterfaceDomain(const unsigned int size);
    ~DDMInterfaceDomain();
  
    const std::unordered_map< unsigned int, gmshfem::domain::Domain< T_Scalar > > &operator[](unsigned int i) const;
    std::unordered_map< unsigned int, gmshfem::domain::Domain< T_Scalar > > &operator[](unsigned int i);
  
    friend class DDMDomain< T_Scalar >;
  };


} // namespace Topology

#endif // H_DDMINTERFACEDOMAIN
