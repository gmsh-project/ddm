#include "BemFormulation.h"

namespace gmshddm
{
  namespace bem
  {
    template< class T_Scalar >
    BemFormulation< T_Scalar >::BemFormulation(const std::string &name) :
      gmshfem::problem::Formulation< T_Scalar >(name)
    {
    }

    template< class T_Scalar >
    void BemFormulation< T_Scalar >::initSystem(const std::string &matrixOptions)
    {
    }
    template< class T_Scalar >
    void BemFormulation< T_Scalar >::removeTerms()
    {
      gmshfem::msg::info << "bem remove terms" << gmshfem::msg::endl;
    }
    template< class T_Scalar >
    void BemFormulation< T_Scalar >::removeSystem()
    {
      gmshfem::msg::info << "bem remove system" << gmshfem::msg::endl;
    }
    template< class T_Scalar >
    void BemFormulation< T_Scalar >::setSystemToZero()
    {
      gmshfem::msg::info << "bem set system to zero" << gmshfem::msg::endl;
    }
    template< class T_Scalar >
    void BemFormulation< T_Scalar >::setRHSToZero()
    {
      gmshfem::msg::info << "bem set rhs to zero" << gmshfem::msg::endl;
    }
    template< class T_Scalar >
    void BemFormulation< T_Scalar >::setPhysicalSource(bool physicalCommutator)
    {
      this->_physicalSourceForIE = physicalCommutator;
    }
    template< class T_Scalar >
    void BemFormulation< T_Scalar >::setArtificialSource(bool artificialCommutator)
    {
      this->_artificialSourceForIE = artificialCommutator;
    }


  } // namespace bem


} // namespace gmshddm
