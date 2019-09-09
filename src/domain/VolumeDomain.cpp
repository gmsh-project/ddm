#include "VolumeDomain.h"
#include "InterfaceDomain.h"

namespace gmshddm
{


  namespace domain
  {


    template< class T_PScalar >
    VolumeDomain< T_PScalar >::VolumeDomain(const unsigned int nDom) :
      _domains(nDom)
    {
    }
  
    template< class T_PScalar >
    VolumeDomain< T_PScalar >::VolumeDomain(const VolumeDomain &other) :
      _domains(other._domains)
    {
    }
  
    template< class T_PScalar >
    VolumeDomain< T_PScalar >::VolumeDomain(VolumeDomain &&other) :
      _domains(std::move(other._domains))
    {
    }

    template< class T_PScalar >
    VolumeDomain< T_PScalar >::~VolumeDomain()
    {
    }
  
    template< class T_PScalar >
    unsigned int VolumeDomain< T_PScalar >::numberOfSubdomains() const
    {
      return _domains.size();
    }
  
    template< class T_PScalar >
    const gmshfem::domain::Domain< T_PScalar > &VolumeDomain< T_PScalar >::operator[](unsigned int i) const
    {
      return _domains[i];
    }
  
    template< class T_PScalar >
    gmshfem::domain::Domain< T_PScalar > &VolumeDomain< T_PScalar >::operator[](unsigned int i)
    {
      return _domains[i];
    }
  
    template< class T_PScalar >
    VolumeDomain< T_PScalar > &VolumeDomain< T_PScalar >::operator|=(const VolumeDomain< T_PScalar > &other)
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        _domains[i] |= other._domains[i];
      }
      return *this;
    }
  
    template< class T_PScalar >
    VolumeDomain< T_PScalar > VolumeDomain< T_PScalar >::operator|(const VolumeDomain< T_PScalar > &other) const
    {
      VolumeDomain domain(*this);
      domain |= other;

      return domain;
    }
  
    template< class T_PScalar >
    VolumeDomain< T_PScalar > &VolumeDomain< T_PScalar >::operator|=(const InterfaceDomain< T_PScalar > &other)
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        for(auto it = other._domains[i].begin(); it != other._domains[i].end(); ++it) {
          _domains[i] |= it->second;
        }
      }
      return *this;
    }
  
    template< class T_PScalar >
    VolumeDomain< T_PScalar > VolumeDomain< T_PScalar >::operator|(const InterfaceDomain< T_PScalar > &other) const
    {
      VolumeDomain domain(*this);
      domain |= other;

      return domain;
    }
  

    template class VolumeDomain< double >;
    template class VolumeDomain< float >;


  } // namespace domain


} // namespace gmshddm
