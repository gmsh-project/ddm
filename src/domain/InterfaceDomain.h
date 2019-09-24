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
      mutable gmshfem::domain::Domain _emptyDomain;

     public:
      InterfaceDomain(const unsigned int nDom);
      InterfaceDomain(const InterfaceDomain &other);
      InterfaceDomain(InterfaceDomain &&other);
      ~InterfaceDomain();

      unsigned int numberOfSubdomains() const;
      unsigned int numberOfNeighbors(unsigned int i) const;

      const gmshfem::domain::Domain &operator()(unsigned int i, unsigned int j) const;
      gmshfem::domain::Domain &operator()(unsigned int i, unsigned int j);
      
      const std::unordered_map< unsigned int, gmshfem::domain::Domain > &operator[](unsigned int i) const;
    
      bool operator==(const InterfaceDomain &other) const;
      bool operator!=(const InterfaceDomain &other) const;
      InterfaceDomain &operator=(const InterfaceDomain &other);
      InterfaceDomain &operator=(InterfaceDomain &&other);
    
      InterfaceDomain &operator|=(const InterfaceDomain &other);
      InterfaceDomain operator|(const InterfaceDomain &other) const;
    
      InterfaceDomain &operator&=(const InterfaceDomain &other);
      InterfaceDomain operator&(const InterfaceDomain &other) const;

      friend class VolumeDomain;
    };


  } // namespace domain


} // namespace gmshddm

#endif // H_INTERFACEDOMAIN
