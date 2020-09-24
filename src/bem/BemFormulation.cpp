#include "BemFormulation.h"

namespace gmshddm
{
  namespace bem
  {
    template< class T_Scalar >
    BemFormulation< T_Scalar >::BemFormulation(const std::string &name) :
      gmshfem::problem::Formulation< T_Scalar >(name), _physicalSourceForIE(false), _artificialSourceForIE(false)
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

    template< class T_Scalar >
    gmshfem::common::Timer BemFormulation< T_Scalar >::assemble(const gmshfem::problem::ElementsSort::Algorithm algo)
    {
      gmshfem::msg::info << "bem assemble" << gmshfem::msg::endl;
      return gmshfem::common::Timer();
    }

    template class BemFormulation< std::complex< double > >;
    template class BemFormulation< double >;

    template class BemFormulation< std::complex< float > >;
    template class BemFormulation< float >;

  } // namespace bem


} // namespace gmshddm
