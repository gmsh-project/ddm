#ifndef H_INTERFACEDOMAIN
#define H_INTERFACEDOMAIN

#include "Domain.h"

#include <unordered_map>
#include <vector>

namespace gmshddm
{


  namespace domain
  {
    class VolumeDomain;
  }

  namespace domain
  {


    class InterfaceDomain
    {
     private:
      std::vector< std::unordered_map< unsigned int, gmshfem::domain::Domain > > _domains;
    
     public:
      InterfaceDomain(const unsigned int nDom);
      ~InterfaceDomain();
    
      unsigned int numberOfSubdomains() const;
      unsigned int numberOfNeighbors(unsigned int i) const;
    
      const std::unordered_map< unsigned int, gmshfem::domain::Domain > &operator[](unsigned int i) const;
      std::unordered_map< unsigned int, gmshfem::domain::Domain > &operator[](unsigned int i);
    
      friend class VolumeDomain;
    };


  } // namespace domain


} // namespace gmshddm

#endif // H_INTERFACEDOMAIN
