#ifndef H_INTERFACE
#define H_INTERFACE

#include "Domain.h"

namespace Topology
{
  template< class T_Scalar >
  class Subdomain;
}

namespace Topology
{


  template< class T_Scalar >
  class Interface
  {
   protected:
    const Subdomain< T_Scalar > *const _neighbor;
    const Domains::Domain< T_Scalar > _border;
    
   public:
    Interface(const int dim, const int tag, const Subdomain< T_Scalar > *const neighbor);
    Interface(const Domains::Domain< T_Scalar > &border, const Subdomain< T_Scalar > *const neighbor);
    virtual ~Interface();
  
    const Subdomain< T_Scalar > *const neighbor() const;
  
    Domains::Domain< T_Scalar > getDomain() const;
  };


}

#endif // H_INTERFACE
