#ifndef H_INTERFACEFIELDNODE
#define H_INTERFACEFIELDNODE

#include "InterfaceField.h"

#include <complex>
#include <vector>

namespace gmshddm
{


  namespace function
  {

    enum class InterfaceFieldNodeType {
      My,
      Neighbor
    };

    template< class T_Op >
    class InterfaceFieldNode final : public gmshfem::function::ExecutionTreeWithDegreeAndLeaves< typename T_Op::D_Scalar, T_Op::D_Degree >
    {
     private:
      T_Op _op;
      const field::InterfaceField< typename T_Op::D_Scalar, gmshfem::field::Form::Form0 > *_field;
      mutable InterfaceFieldNodeType _type;
      mutable int _i;
      mutable int _j;

     public:
      InterfaceFieldNode(const field::InterfaceField< typename T_Op::D_Scalar, gmshfem::field::Form::Form0 > *const field) :
        _op(), _field(field), _type(InterfaceFieldNodeType::My), _i(-1), _j(-1)
      {
      }

      InterfaceFieldNode(const T_Op &other, const field::InterfaceField< typename T_Op::D_Scalar, gmshfem::field::Form::Form0 > *const field) :
        _op(other), _field(field), _type(InterfaceFieldNodeType::My), _i(-1), _j(-1)
      {
      }

      virtual ~InterfaceFieldNode()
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
    
      virtual void setType(const InterfaceFieldNodeType &type) const
      {
        _type = type;
      }
    
      virtual void setIJ(const int i, const int j) const
      {
        _i = i;
        _j = j;
      }

      virtual gmshfem::function::ExecutionTreeWithDegreeAndLeaves< typename T_Op::D_Scalar, T_Op::D_Degree > *copy() const override
      {
        if(_i == -1 || _j == -1) {
          InterfaceFieldNode< T_Op > *cp = new InterfaceFieldNode< T_Op >(_op, _field);
          cp->setType(_type);
          if(this->_memorize) cp->memorize();
          return cp;
        }
        gmshfem::function::FieldNode< T_Op > *cp = new gmshfem::function::FieldNode< T_Op >(_type == InterfaceFieldNodeType::My ? &(*_field)[_i].at(_j) : &(*_field)[_j].at(_i));
        if(this->_memorize) cp->memorize();
        return cp;
      }

    };
  
    template< class T_Scalar >
    gmshfem::function::ScalarFunction< T_Scalar > my(const field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      InterfaceFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > > *node = new InterfaceFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field);
      node->setType(InterfaceFieldNodeType::My);
      return gmshfem::function::ScalarFunction< T_Scalar >(node);
    }
  
    template< class T_Scalar >
    gmshfem::function::ScalarFunction< T_Scalar > neighbor(const field::InterfaceField< T_Scalar, gmshfem::field::Form::Form0 > &field)
    {
      InterfaceFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > > *node = new InterfaceFieldNode< gmshfem::function::None< T_Scalar, gmshfem::Degree::Degree0 > >(&field);
      node->setType(InterfaceFieldNodeType::Neighbor);
      return gmshfem::function::ScalarFunction< T_Scalar >(node);
    }
  
  
  } // namespace function


} // namespace gmshddm


#endif // H_INTERFACEFIELDNODE
