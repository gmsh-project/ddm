#ifndef H_INTERFACEFIELDNODE
#define H_INTERFACEFIELDNODE

#include "DDMFieldInterface.h"

#include <complex>
#include <vector>

namespace Functions
{

  enum class InterfaceFieldNodeType {
    My,
    Neighbor
  };

  template< class T_Op >
  class InterfaceFieldNode final : public ExecutionTreeWithDegreeAndLeaves< typename T_Op::D_Scalar, T_Op::D_Degree >
  {
   private:
    T_Op _op;
    const Fields::InterfaceField< typename T_Op::D_Scalar, Fields::Form::Form0 > *_field;
    mutable InterfaceFieldNodeType _type;
    mutable int _i;
    mutable int _j;

   public:
    InterfaceFieldNode(const Fields::InterfaceField< typename T_Op::D_Scalar, Fields::Form::Form0 > *const field) :
      _op(), _field(field), _type(InterfaceFieldNodeType::My), _i(-1), _j(-1)
    {
    }

    InterfaceFieldNode(const T_Op &other, const Fields::InterfaceField< typename T_Op::D_Scalar, Fields::Form::Form0 > *const field) :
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
  
    virtual void fixFieldPointers(const std::vector< const Fields::FieldInterface< typename T_Op::D_Scalar > * > &fields) const override
    {
    }

    virtual void evaluate(std::vector< typename MathObject< typename T_Op::D_Scalar, T_Op::D_Degree >::Object > &values, const std::vector< Scalar::Precision< typename T_Op::D_Scalar > > &points, const std::vector< Scalar::Precision< typename T_Op::D_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const override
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

    virtual ExecutionTreeWithDegreeAndLeaves< typename T_Op::D_Scalar, T_Op::D_Degree > *copy() const override
    {
      if(_i == -1 || _j == -1) {
        InterfaceFieldNode< T_Op > *cp = new InterfaceFieldNode< T_Op >(_op, _field);
        cp->setType(_type);
        if(this->_memorize) cp->memorize();
        return cp;
      }
      FieldNode< T_Op > *cp = new FieldNode< T_Op >(_type == InterfaceFieldNodeType::My ? &(*_field)[_i].at(_j) : &(*_field)[_j].at(_i));
      if(this->_memorize) cp->memorize();
      return cp;
    }

  };
  
  template< class T_Scalar >
  ScalarFunction< T_Scalar > my(const Fields::InterfaceField< T_Scalar, Fields::Form::Form0 > &field)
  {
    InterfaceFieldNode< None< T_Scalar, Degree::Degree0 > > *node = new InterfaceFieldNode< None< T_Scalar, Degree::Degree0 > >(&field);
    node->setType(InterfaceFieldNodeType::My);
    return ScalarFunction< T_Scalar >(node);
  }
 
  template< class T_Scalar >
  ScalarFunction< T_Scalar > neighbor(const Fields::InterfaceField< T_Scalar, Fields::Form::Form0 > &field)
  {
    InterfaceFieldNode< None< T_Scalar, Degree::Degree0 > > *node = new InterfaceFieldNode< None< T_Scalar, Degree::Degree0 > >(&field);
    node->setType(InterfaceFieldNodeType::Neighbor);
    return ScalarFunction< T_Scalar >(node);
  }
  
  


} // namespace Functions


#endif // H_INTERFACEFIELDNODE
