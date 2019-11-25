#include "InterfaceDomain.h"

#include "VolumeDomain.h"

namespace gmshddm
{


  namespace domain
  {


    InterfaceDomain::InterfaceDomain(const unsigned int nDom) :
      _domains(nDom), _emptyDomain()
    {
    }
  
    InterfaceDomain::InterfaceDomain(const InterfaceDomain &other) :
      _domains(other._domains), _emptyDomain()
    {
    }
  
    InterfaceDomain::InterfaceDomain(InterfaceDomain &&other) :
      _domains(std::move(other._domains)), _emptyDomain()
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

    const gmshfem::domain::Domain &InterfaceDomain::operator()(unsigned int i, unsigned int j) const
    {
      auto it = _domains[i].find(j);
      if(it == _domains[i].end()) {
        _emptyDomain.clear();
        return _emptyDomain;
      }
      return _domains[i].at(j);
    }
    
    gmshfem::domain::Domain &InterfaceDomain::operator()(unsigned int i, unsigned int j)
    {
      auto it = _domains[i].find(j);
      if(it == _domains[i].end()) {
        _domains[i].insert(std::make_pair(j, gmshfem::domain::Domain()));
        return _domains[i].at(j);
      }
      return _domains[i].at(j);
    }
    
    const std::unordered_map< unsigned int, gmshfem::domain::Domain > &InterfaceDomain::operator[](unsigned int i) const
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
      for(unsigned int i = 0; i < other._domains.size(); ++i) {
        for(auto it = other._domains[i].begin(); it != other._domains[i].end(); ++it) {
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
