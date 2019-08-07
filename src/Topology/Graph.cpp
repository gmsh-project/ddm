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
    Subdomain< T_Scalar > *subdomain = new Subdomain< T_Scalar >(dim, tag, _subdomains.size());
    _subdomains.push_back(subdomain);
    return subdomain;
  }

  template< class T_Scalar >
  Subdomain< T_Scalar > *Graph< T_Scalar >::addSubdomain(const Domains::Domain< T_Scalar > &domain)
  {
    Subdomain< T_Scalar > *subdomain = new Subdomain< T_Scalar >(domain, _subdomains.size());
    _subdomains.push_back(subdomain);
    return subdomain;
  }
  
  template< class T_Scalar >
  Subdomain< T_Scalar > *Graph< T_Scalar >::operator[](unsigned int i) const
  {
    return _subdomains[i];
  }
  
  
  template class Graph< double >;
  template class Graph< float >;


} // namespace Topology

