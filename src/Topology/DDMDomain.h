#ifndef H_DDMDOMAIN
#define H_DDMDOMAIN

#include "Domain.h"

namespace Topology
{


  template< class T_Scalar >
  class DDMDomain
  {
   private:
    std::vector< Domains::Domain< T_Scalar > > _domains;
  
   public:
    DDMDomain(const unsigned int size);
    ~DDMDomain();
  
    Domains::Domain< T_Scalar > &operator[](unsigned int i) const;
  };


} // namespace Topology

#endif // H_DDMDOMAIN
