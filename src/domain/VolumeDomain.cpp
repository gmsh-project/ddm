#include "VolumeDomain.h"
#include "InterfaceDomain.h"

namespace gmshddm
{


  namespace domain
  {


    VolumeDomain::VolumeDomain(const unsigned int nDom) :
      _domains(nDom)
    {
    }
  
    VolumeDomain::VolumeDomain(const VolumeDomain &other) :
      _domains(other._domains)
    {
    }
  
    VolumeDomain::VolumeDomain(VolumeDomain &&other) :
      _domains(std::move(other._domains))
    {
    }

    VolumeDomain::~VolumeDomain()
    {
    }
  
    unsigned int VolumeDomain::numberOfSubdomains() const
    {
      return _domains.size();
    }
  
    const gmshfem::domain::Domain &VolumeDomain::operator[](unsigned int i) const
    {
      return _domains[i];
    }
  
    gmshfem::domain::Domain &VolumeDomain::operator[](unsigned int i)
    {
      return _domains[i];
    }
  
    VolumeDomain &VolumeDomain::operator|=(const VolumeDomain &other)
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        _domains[i] |= other._domains[i];
      }
      return *this;
    }
  
    VolumeDomain VolumeDomain::operator|(const VolumeDomain &other) const
    {
      VolumeDomain domain(*this);
      domain |= other;

      return domain;
    }
  
    VolumeDomain &VolumeDomain::operator|=(const InterfaceDomain &other)
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        for(auto it = other._domains[i].begin(); it != other._domains[i].end(); ++it) {
          _domains[i] |= it->second;
        }
      }
      return *this;
    }
  
    VolumeDomain VolumeDomain::operator|(const InterfaceDomain &other) const
    {
      VolumeDomain domain(*this);
      domain |= other;

      return domain;
    }


  } // namespace domain


} // namespace gmshddm
