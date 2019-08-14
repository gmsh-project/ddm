#ifndef H_DDMFIELDNODE
#define H_DDMFIELDNODE

#include "DDMFieldInterface.h"

#include <complex>
#include <vector>

namespace Functions
{


  template< class T_Op >
  class DDMFieldNode final : public ExecutionTreeWithDegree< typename T_Op::D_Scalar, T_Op::D_Degree >
  {
   private:
    T_Op _op;
    mutable const Fields::DDMFieldInterface< typename T_Op::D_Scalar > *_field;

   public:
    DDMFieldNode(const Fields::DDMFieldInterface< typename T_Op::D_Scalar > *const field) :
      _op(), _field(field)
    {
    }

    DDMFieldNode(const T_Op &other, const Fields::DDMFieldInterface< typename T_Op::D_Scalar > *const field) :
      _op(other), _field(field)
    {
    }

    virtual ~DDMFieldNode()
    {
    }
  
    virtual Arity arity() const override
    {
      return Arity::Nullary;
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

    virtual DDMFieldNode< T_Op > *copy() const override
    {
      DDMFieldNode< T_Op > *cp = new DDMFieldNode< T_Op >(_op, _field);
      if(this->_memorize) cp->memorize();
      return cp;
    }
  
    FieldNode< T_Op > *getFieldNode(const unsigned int subdomainTag) const
    {
      FieldNode< T_Op > *cp = new FieldNode< T_Op >(_op, field);
      if(this->_memorize) cp->memorize();
      return cp;
    }
  };


} // namespace Functions


#endif // H_DDMFIELDNODE
