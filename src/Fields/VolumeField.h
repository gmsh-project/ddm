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
  
  
  template< class T_Scalar, Fields::Form T_Form >
  class VolumeField : public DDMFieldInterface< T_Scalar >
  {
   private:
    std::vector< Field< T_Scalar, T_Form > >_fields;
  
   public:
    VolumeField(const std::string &name, const Topology::Graph< Scalar::Precision< T_Scalar > > &graph, const Topology::DDMDomain< Scalar::Precision< T_Scalar > > &domains, const Problem::FunctionSpaceType &type, const unsigned int degree = 1);
    ~VolumeField();
  
    virtual Fields::Form form() const;
    
    const Field< T_Scalar, T_Form > *operator[](const unsigned int i) const;
  
    operator Functions::Function< T_Scalar, Degree::Degree0 >() const;
  };


} // namespace Fields


#endif // H_VOLUMEFIELD
