#ifndef H_DDMDOMAIN
#define H_DDMDOMAIN

#include "Domain.h"

namespace Topology {
  template< class T_Scalar >
  class DDMInterfaceDomain;
}

namespace Topology
{


  template< class T_Scalar >
  class DDMDomain
  {
   private:
    std::vector< gmshfem::domain::Domain< T_Scalar > > _domains;
  
   public:
    DDMDomain(const unsigned int size);
    ~DDMDomain();
  
    const gmshfem::domain::Domain< T_Scalar > &operator[](unsigned int i) const;
    gmshfem::domain::Domain< T_Scalar > &operator[](unsigned int i);
  
    DDMDomain< T_Scalar > &operator|(const DDMDomain< T_Scalar > & other);
    DDMDomain< T_Scalar > &operator|(const DDMInterfaceDomain< T_Scalar > & other);
  
    friend class DDMInterfaceDomain< T_Scalar >;
  };


} // namespace Topology

#endif // H_DDMDOMAIN
