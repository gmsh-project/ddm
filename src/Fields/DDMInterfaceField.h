#ifndef H_DDMINTERFACEFIELD
#define H_DDMINTERFACEFIELD

#include "DDMFieldInterface.h"
#include "Graph.h"

#include "Formulation.h"
#include "Resolution.h"

#include <vector>
#include <string>
#include <unordered_map>

namespace Fields
{
  
  
  template< class T_Scalar, Fields::Form T_Form >
  class DDMInterfaceField : public DDMFieldInterface< T_Scalar >
  {
   private:
    std::vector< std::unordered_map< unsigned int, Field< T_Scalar, T_Form > > >_fields;
  
   public:
    DDMInterfaceField(const std::string &name, const Topology::Graph< Scalar::Precision< T_Scalar > > &graph, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domains, const Problem::FunctionSpaceType &type, const unsigned int degree = 1);
    ~DDMInterfaceField();
  };
  
  


} // namespace Fields


#endif // H_DDMINTERFACEFIELD
