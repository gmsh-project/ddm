#include "InterfaceDomain.h"
#include "VolumeDomain.h"

namespace gmshddm
{


  namespace domain
  {


    template< class T_PScalar >
    InterfaceDomain< T_PScalar >::InterfaceDomain(const unsigned int nDom) :
      _domains(nDom)
    {
    }

    template< class T_PScalar >
    InterfaceDomain< T_PScalar >::~InterfaceDomain()
    {
    }
  
    template< class T_PScalar >
    const std::unordered_map< unsigned int, gmshfem::domain::Domain< T_PScalar > > &InterfaceDomain< T_PScalar >::operator[](unsigned int i) const
    {
      return _domains[i];
    }
  
    template< class T_PScalar >
    std::unordered_map< unsigned int, gmshfem::domain::Domain< T_PScalar > > &InterfaceDomain< T_PScalar >::operator[](unsigned int i)
    {
      return _domains[i];
    }
  

    template class InterfaceDomain< double >;
    template class InterfaceDomain< float >;


  } // namespace domain


} // namespace gmshddm
