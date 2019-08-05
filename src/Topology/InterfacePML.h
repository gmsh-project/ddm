#ifndef H_INTERFACEPML
#define H_INTERFACEPML

#include "Interface.h"

namespace Topology
{


  template< class T_Scalar >
  class InterfacePML : public Interface< T_Scalar >
  {
   private:
    const Domains::Domain< T_Scalar > _pml;
    
   public:
    InterfacePML(const int dim, const int tag, const int tagPml, const Subdomain< T_Scalar > *const neighbor);
    InterfacePML(const Domains::Domain< T_Scalar > &border, const Domains::Domain< T_Scalar > &pml, const Subdomain< T_Scalar > *const neighbor);
    ~InterfacePML();
  };


}

#endif // H_INTERFACEPML
