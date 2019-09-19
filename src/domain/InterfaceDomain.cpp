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
  
    InterfaceDomain::InterfaceDomain(const InterfaceDomain &other) :
      _domains(other._domains)
    {
    }
  
    InterfaceDomain::InterfaceDomain(InterfaceDomain &&other) :
      _domains(std::move(other._domains))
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
  
    bool InterfaceDomain::operator==(const InterfaceDomain &other) const
    {
      return _domains == other._domains;
    }
  
    bool InterfaceDomain::operator!=(const InterfaceDomain &other) const
    {
      return !((*this) == other);
    }
  
    InterfaceDomain &InterfaceDomain::operator=(const InterfaceDomain &other)
    {
      _domains = other._domains;
      return *this;
    }
  
    InterfaceDomain &InterfaceDomain::operator=(InterfaceDomain &&other)
    {
      _domains = std::move(other._domains);
      return *this;
    }
  
    InterfaceDomain &InterfaceDomain::operator|=(const InterfaceDomain &other)
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        for(auto it = _domains[i].begin(); it != _domains[i].end(); ++it) {
          _domains[i][it->first] |= it->second;
        }
      }
      return *this;
    }

    InterfaceDomain InterfaceDomain::operator|(const InterfaceDomain &other) const
    {
      InterfaceDomain domain(*this);
      domain |= other;

      return domain;
    }
  
    InterfaceDomain &InterfaceDomain::operator&=(const InterfaceDomain &other)
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        for(auto it = _domains[i].begin(); it != _domains[i].end(); ++it) {
          _domains[i][it->first] &= it->second;
        }
      }
      return *this;
    }

    InterfaceDomain InterfaceDomain::operator&(const InterfaceDomain &other) const
    {
      InterfaceDomain domain(*this);
      domain &= other;

      return domain;
    }


  } // namespace domain


} // namespace gmshddm
