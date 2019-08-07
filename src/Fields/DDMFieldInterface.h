#ifndef H_DDMFIELDINTERFACE
#define H_DDMFIELDINTERFACE

#include <string>

namespace Fields
{
  
  
  template< class T_Scalar >
  class DDMFieldInterface
  {
   protected:
    const std::string _name;
  
   public:
    DDMFieldInterface(const std::string &name);
    ~DDMFieldInterface();
  };


} // namespace Fields


#endif // H_DDMFIELDINTERFACE
