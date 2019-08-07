#ifndef H_DDMFIELD
#define H_DDMFIELD

#include "Graph.h"

#include "Formulation.h"
#include "Resolution.h"

#include <vector>
#include <string>

namespace Fields
{
  
  
  template< class T_Scalar, Fields::Form T_Form >
  class DDMField
  {
   private:
    const std::string _name;
    std::vector< Field< T_Scalar, T_Form > >_fields;
  
   public:
    DDMField(const std::string &name, const Topology::Graph< Scalar::Precision< T_Scalar > > &graph, const Problem::FunctionSpaceType &type, const unsigned int degree = 1);
    ~DDMField();
  };
  
  


} // namespace Fields


#endif // H_DDMFIELD
