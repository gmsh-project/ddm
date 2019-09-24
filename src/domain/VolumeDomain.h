#ifndef H_VOLUMEDOMAIN
#define H_VOLUMEDOMAIN

#include "Domain.h"

#include <vector>

namespace gmshddm
{


  namespace domain
  {
    class InterfaceDomain;
  }

  namespace domain
  {


    class VolumeDomain
    {
     private:
      std::vector< gmshfem::domain::Domain > _domains;

     public:
      VolumeDomain(const unsigned int nDom);
      VolumeDomain(const VolumeDomain &other);
      VolumeDomain(VolumeDomain &&other);
      VolumeDomain(const InterfaceDomain &other);
      VolumeDomain(InterfaceDomain &&other);
      ~VolumeDomain();

      unsigned int numberOfSubdomains() const;

      const gmshfem::domain::Domain &operator()(unsigned int i) const;
      gmshfem::domain::Domain &operator()(unsigned int i);
    
      bool operator==(const VolumeDomain &other) const;
      bool operator!=(const VolumeDomain &other) const;
      VolumeDomain &operator=(const VolumeDomain &other);
      VolumeDomain &operator=(VolumeDomain &&other);
      VolumeDomain &operator=(const InterfaceDomain &other);
      VolumeDomain &operator=(InterfaceDomain &&other);

      VolumeDomain &operator|=(const VolumeDomain &other);
      VolumeDomain operator|(const VolumeDomain &other) const;
    
      VolumeDomain &operator&=(const VolumeDomain &other);
      VolumeDomain operator&(const VolumeDomain &other) const;
        
      VolumeDomain &operator|=(const InterfaceDomain &other);
      VolumeDomain operator|(const InterfaceDomain &other) const;

      friend class InterfaceDomain;
    };


  } // namespace domain


} // namespace gmshddm

#endif // H_VOLUMEDOMAIN
