#include "InterfaceDomain.h"
#include "VolumeDomain.h"

namespace gmshddm
{


  namespace domain
  {


    InterfaceDomain::InterfaceDomain(const unsigned int nDom) :
      _domains(nDom)
    {
    }

    InterfaceDomain::~InterfaceDomain()
    {
    }
  
    unsigned int InterfaceDomain::numberOfSubdomains() const
    {
      return _domains.size();
    }
  
    unsigned int InterfaceDomain::numberOfNeighbors(unsigned int i) const
    {
      return _domains[i].size();
    }
  
    const std::unordered_map< unsigned int, gmshfem::domain::Domain > &InterfaceDomain::operator[](unsigned int i) const
    {
      return _domains[i];
    }
  
    std::unordered_map< unsigned int, gmshfem::domain::Domain > &InterfaceDomain::operator[](unsigned int i)
    {
      return _domains[i];
    }


  } // namespace domain


} // namespace gmshddm
