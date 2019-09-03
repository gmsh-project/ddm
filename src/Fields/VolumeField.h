#ifndef H_VOLUMEFIELD
#define H_VOLUMEFIELD

#include "DDMFieldInterface.h"
#include "Graph.h"

#include "Formulation.h"
#include "Resolution.h"

#include <vector>
#include <string>

namespace Fields
{
  
  
  template< class T_Scalar, gmshfem::field::Form T_Form >
  class VolumeField : public DDMFieldInterface< T_Scalar >
  {
   private:
    std::vector< gmshfem::field::Field< T_Scalar, T_Form > >_fields;
  
   public:
    VolumeField(const std::string &name, const Topology::Graph< gmshfem::scalar::Precision< T_Scalar > > &graph, const Topology::DDMDomain< gmshfem::scalar::Precision< T_Scalar > > &domains, const gmshfem::problem::FunctionSpaceType &type, const unsigned int degree = 1);
    ~VolumeField();
  
    virtual gmshfem::field::Form form() const;
    
    const gmshfem::field::Field< T_Scalar, T_Form > *operator[](const unsigned int i) const;
  
    operator gmshfem::function::Function< T_Scalar, gmshfem::Degree::Degree0 >() const;
  };


} // namespace Fields


#endif // H_VOLUMEFIELD
