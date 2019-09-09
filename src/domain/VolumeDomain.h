#ifndef H_VOLUMEDOMAIN
#define H_VOLUMEDOMAIN

#include "Domain.h"

#include <vector>

namespace gmshddm
{


  namespace domain
  {
    template< class T_PScalar >
    class InterfaceDomain;
  }

  namespace domain
  {


    template< class T_PScalar >
    class VolumeDomain
    {
     private:
      std::vector< gmshfem::domain::Domain< T_PScalar > > _domains;
    
     public:
      VolumeDomain(const unsigned int nDom);
      VolumeDomain(const VolumeDomain &other);
      VolumeDomain(VolumeDomain &&other);
      ~VolumeDomain();
    
      unsigned int numberOfSubdomains() const;
    
      const gmshfem::domain::Domain< T_PScalar > &operator[](unsigned int i) const;
      gmshfem::domain::Domain< T_PScalar > &operator[](unsigned int i);
    
      VolumeDomain< T_PScalar > &operator|=(const VolumeDomain< T_PScalar > & other);
      VolumeDomain< T_PScalar > operator|(const VolumeDomain< T_PScalar > & other) const;
      VolumeDomain< T_PScalar > &operator|=(const InterfaceDomain< T_PScalar > & other);
      VolumeDomain< T_PScalar > operator|(const InterfaceDomain< T_PScalar > & other) const;
    
      friend class InterfaceDomain< T_PScalar >;
    };


  } // namespace domain


} // namespace gmshddm

#endif // H_VOLUMEDOMAIN
