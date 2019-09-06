#ifndef H_VOLUMEFIELDNODE
#define H_VOLUMEFIELDNODE

#include "VolumeField.h"

#include <complex>
#include <vector>

namespace gmshddm
{


  namespace function
  {


    template< class T_Op >
    class VolumeFieldNode final : public gmshfem::function::ExecutionTreeWithDegreeAndLeaves< typename T_Op::D_Scalar, T_Op::D_Degree >
    {
     private:
      T_Op _op;
      const field::VolumeField< typename T_Op::D_Scalar, gmshfem::field::Form::Form0 > *_field;
      mutable int _i;

     public:
      VolumeFieldNode(const field::VolumeField< typename T_Op::D_Scalar, gmshfem::field::Form::Form0 > *const field) :
        _op(), _field(field), _i(-1)
      {
      }

      VolumeFieldNode(const T_Op &other, const field::VolumeField< typename T_Op::D_Scalar, gmshfem::field::Form::Form0 > *const field) :
        _op(other), _field(field), _i(-1)
      {
      }

      virtual ~VolumeFieldNode()
      {
      }

      virtual bool isConstant(const std::pair< int, int > &entity) const override
      {
        return false;
      }

      virtual bool haveField() const override
      {
        return true;
      }

      virtual bool haveField(const std::pair< int, int > &entity) const override
      {
        return true;
      }
    
      virtual void fixFieldPointers(const std::vector< const gmshfem::field::FieldInterface< typename T_Op::D_Scalar > * > &fields) const override
      {
      }

      virtual void evaluate(std::vector< typename gmshfem::MathObject< typename T_Op::D_Scalar, T_Op::D_Degree >::Object > &values, const std::vector< gmshfem::scalar::Precision< typename T_Op::D_Scalar > > &points, const std::vector< gmshfem::scalar::Precision< typename T_Op::D_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const override
      {
      }

      virtual void convertPhysicalsToEntities() const override
      {
      }
    
      virtual void setI(const int i) const
      {
        _i = i;
      }

      virtual gmshfem::function::ExecutionTreeWithDegreeAndLeaves< typename T_Op::D_Scalar, T_Op::D_Degree > *copy() const override
      {
        if(_i == -1) {
          VolumeFieldNode< T_Op > *cp = new VolumeFieldNode< T_Op >(_op, _field);
          if(this->_memorize) cp->memorize();
          return cp;
        }
        gmshfem::function::FieldNode< T_Op > *cp = new gmshfem::function::FieldNode< T_Op >(&(*_field)[_i]);
        if(this->_memorize) cp->memorize();
        return cp;
      }

    };


  } // namespace function


} // namespace gmshddm


#endif // H_VOLUMEFIELDNODE
