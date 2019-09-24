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
  
    VolumeDomain::VolumeDomain(const InterfaceDomain &other) :
      _domains(other._domains.size())
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        for(auto it = other._domains[i].begin(); it != other._domains[i].end(); ++it) {
          _domains[i] |= it->second;
        }
      }
    }

    VolumeDomain::VolumeDomain(InterfaceDomain &&other) :
      _domains(other._domains.size())
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        for(auto it = other._domains[i].begin(); it != other._domains[i].end(); ++it) {
          _domains[i] |= it->second;
        }
      }
      other._domains.clear();
    }

    VolumeDomain::~VolumeDomain()
    {
    }

    unsigned int VolumeDomain::numberOfSubdomains() const
    {
      return _domains.size();
    }

    const gmshfem::domain::Domain &VolumeDomain::operator()(unsigned int i) const
    {
      return _domains[i];
    }
    
    gmshfem::domain::Domain &VolumeDomain::operator()(unsigned int i)
    {
      return _domains[i];
    }
  
    bool VolumeDomain::operator==(const VolumeDomain &other) const
    {
      return _domains == other._domains;
    }
  
    bool VolumeDomain::operator!=(const VolumeDomain &other) const
    {
      return !((*this) == other);
    }
  
    VolumeDomain &VolumeDomain::operator=(const VolumeDomain &other)
    {
      _domains = other._domains;
      return *this;
    }
  
    VolumeDomain &VolumeDomain::operator=(VolumeDomain &&other)
    {
      _domains = std::move(other._domains);
      return *this;
    }
  
    VolumeDomain &VolumeDomain::operator=(const InterfaceDomain &other)
    {
     for(unsigned int i = 0; i < _domains.size(); ++i) {
        _domains[i] = gmshfem::domain::Domain();
        for(auto it = other._domains[i].begin(); it != other._domains[i].end(); ++it) {
          _domains[i] |= it->second;
        }
      }
      return *this;
    }
  
    VolumeDomain &VolumeDomain::operator=(InterfaceDomain &&other)
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        _domains[i] = gmshfem::domain::Domain();
        for(auto it = other._domains[i].begin(); it != other._domains[i].end(); ++it) {
          _domains[i] |= it->second;
        }
      }
      other._domains.clear();
      return *this;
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
  
    VolumeDomain &VolumeDomain::operator&=(const VolumeDomain &other)
    {
      for(unsigned int i = 0; i < _domains.size(); ++i) {
        _domains[i] &= other._domains[i];
      }
      return *this;
    }

    VolumeDomain VolumeDomain::operator&(const VolumeDomain &other) const
    {
      VolumeDomain domain(*this);
      domain &= other;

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
