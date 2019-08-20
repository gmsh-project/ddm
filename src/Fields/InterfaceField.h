#ifndef H_INTERFACEFIELD
#define H_INTERFACEFIELD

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
  class InterfaceField : public DDMFieldInterface< T_Scalar >
  {
   private:
    std::vector< std::unordered_map< unsigned int, Field< T_Scalar, T_Form > > >_fields;
  
   public:
    InterfaceField(const std::string &name, const Topology::Graph< Scalar::Precision< T_Scalar > > &graph, const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domains, const Problem::FunctionSpaceType &type, const unsigned int degree = 1);
    ~InterfaceField();
  
    virtual Fields::Form form() const;
  
    const std::unordered_map< unsigned int, Field< T_Scalar, T_Form > > &operator[](const unsigned int i) const;
    std::unordered_map< unsigned int, Field< T_Scalar, T_Form > > &operator[](const unsigned int i);
  };
  
  


} // namespace Fields


#endif // H_INTERFACEFIELD
