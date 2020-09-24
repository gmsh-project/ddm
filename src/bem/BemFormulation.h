#ifndef H_GMSHDDM_BEMFORMULATION
#define H_GMSHDDM_BEMFORMULATION

#include <gmshfem/Formulation.h>
#include <gmshfem/Message.h>

namespace gmshddm
{


  namespace bem
  {

    template< class T_Scalar >
    class BemFormulation : public gmshfem::problem::Formulation< T_Scalar >
    {
     protected:
      bool _physicalSourceForIE;
      bool _artificialSourceForIE;

     public:
      BemFormulation(const std::string &name);
      virtual void initSystem(const std::string &matrixOptions = "");
      virtual void removeTerms();
      virtual void removeSystem();
      virtual void setSystemToZero();
      virtual void setRHSToZero();
      virtual void setPhysicalSource(bool physicalCommutator);
      virtual void setArtificialSource(bool artificialCommutator);
      virtual gmshfem::common::Timer
      assemble(const gmshfem::problem::ElementsSort::Algorithm algo =
                 gmshfem::common::Options::instance()->elementsSortAlgorithm);
    };


  } // namespace bem
} // namespace gmshddm

#endif // H_GMSHDDM_BEMFORMULATION
