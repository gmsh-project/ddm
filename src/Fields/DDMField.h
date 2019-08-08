#ifndef H_DDMFIELD
#define H_DDMFIELD

#include "DDMFieldInterface.h"
#include "Graph.h"

#include "Formulation.h"
#include "Resolution.h"

#include <vector>
#include <string>

namespace Fields
{
  
  
  template< class T_Scalar, Fields::Form T_Form >
  class DDMField : public DDMFieldInterface< T_Scalar >
  {
   private:
    std::vector< Field< T_Scalar, T_Form > >_fields;
  
   public:
    DDMField(const std::string &name, const Topology::Graph< Scalar::Precision< T_Scalar > > &graph, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domains, const Problem::FunctionSpaceType &type, const unsigned int degree = 1);
    ~DDMField();
  
    const Field< T_Scalar, T_Form > *operator[](const unsigned int i) const;
  };


} // namespace Fields


#endif // H_DDMFIELD
