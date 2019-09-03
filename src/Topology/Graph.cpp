#include "Graph.h"

#include "Subdomain.h"

namespace Topology
{


  template< class T_Scalar >
  Graph< T_Scalar >::Graph() :
    _subdomains()
  {

  }

  template< class T_Scalar >
  Graph< T_Scalar >::~Graph()
  {
    for(auto it = _subdomains.begin(); it != _subdomains.end(); ++it) {
      delete *it;
    }
  }

  template< class T_Scalar >
  unsigned int Graph< T_Scalar >::numberOfSubdomain() const
  {
    return _subdomains.size();
  }

  template< class T_Scalar >
  Subdomain< T_Scalar > *Graph< T_Scalar >::addSubdomain(const int dim, const int tag)
  {
    Subdomain< T_Scalar > *subdomain = new Subdomain< T_Scalar >(_subdomains.size());
    subdomain->addDomain("omega", dim, tag);
    _subdomains.push_back(subdomain);
    return subdomain;
  }

  template< class T_Scalar >
  Subdomain< T_Scalar > *Graph< T_Scalar >::addSubdomain(const gmshfem::domain::Domain< T_Scalar > &domain)
  {
    Subdomain< T_Scalar > *subdomain = new Subdomain< T_Scalar >(_subdomains.size());
    subdomain->addDomain("omega", domain);
    _subdomains.push_back(subdomain);
    return subdomain;
  }
  
  template< class T_Scalar >
  Subdomain< T_Scalar > *Graph< T_Scalar >::operator[](unsigned int i) const
  {
    return _subdomains[i];
  }
  
  template< class T_Scalar >
  DDMDomain< T_Scalar > Graph< T_Scalar >::domain(const std::string &name) const
  {
    DDMDomain< T_Scalar > domains(_subdomains.size());
    for(unsigned int i = 0; i < _subdomains.size(); ++i) {
      domains[i] = _subdomains[i]->getDomain(name);
    }
    return domains;
  }
  
  template< class T_Scalar >
  DDMInterfaceDomain< T_Scalar > Graph< T_Scalar >::interfaceDomain(const std::string &name) const
  {
    DDMInterfaceDomain< T_Scalar > domains(_subdomains.size());
    for(unsigned int i = 0; i < _subdomains.size(); ++i) {
      for(auto it = _subdomains[i]->begin(); it != _subdomains[i]->end(); ++it) {
        domains[i].insert(std::make_pair((*it)->neighbor()->tag(), (*it)->getDomain(name)));
      }
    }
    return domains;
  }
  
  template< class T_Scalar >
  void Graph< T_Scalar >::convertPhysicalsToEntities() const
  {
    for(unsigned int i = 0; i < _subdomains.size(); ++i) {
      _subdomains[i]->convertPhysicalsToEntities();
    }
  }
  
  
  template class Graph< double >;
  template class Graph< float >;


} // namespace Topology

