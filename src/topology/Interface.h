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
    std::map< std::string, gmshfem::domain::Domain< T_Scalar > > _domains;
    
   public:
    Interface(const Subdomain< T_Scalar > *const neighbor);
    virtual ~Interface();
  
    const Subdomain< T_Scalar > *neighbor() const;
  
    gmshfem::domain::Domain< T_Scalar > getDomain(const std::string &name) const;
  
    void addDomain(const std::string &name, const int dim, const int tag);
    void addDomain(const std::string &name, const gmshfem::domain::Domain< T_Scalar > &domain);
  
    void convertPhysicalsToEntities() const;
  };


}

#endif // H_INTERFACE
