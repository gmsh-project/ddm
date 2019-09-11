#ifndef H_INTERFACENULLARYNODE
#define H_INTERFACENULLARYNODE

#include "InterfaceNode.h"

#include <complex>
#include <vector>

namespace gmshddm
{


  namespace function
  {

    template< class T_Op >
    class InterfaceNullaryNode final : public gmshfem::function::ExecutionTreeWithDegreeAndLeaves< typename T_Op::D_Scalar, T_Op::D_Degree >, public InterfaceNode
    {
     private:
      T_Op _op;

     public:
      InterfaceNullaryNode() :
        InterfaceNode(), _op()
      {
      }

      InterfaceNullaryNode(const T_Op &other) :
        InterfaceNode(), _op(other)
      {
      }

      virtual ~InterfaceNullaryNode()
      {
      }

      virtual bool isConstant(const std::pair< int, int > &entity) const override
      {
        return _op.isConstant();
      }

      virtual bool haveField() const override
      {
        return false;
      }

      virtual bool haveField(const std::pair< int, int > &entity) const override
      {
        return false;
      }
    
      virtual void fixFieldPointers(const std::vector< const gmshfem::field::FieldInterface< typename T_Op::D_Scalar > * > &fields) const override
      {
      }

      virtual void evaluate(std::vector< typename gmshfem::MathObject< typename T_Op::D_Scalar, T_Op::D_Degree >::Object > &values, const std::vector< gmshfem::scalar::Precision< typename T_Op::D_Scalar > > &points, const std::vector< gmshfem::scalar::Precision< typename T_Op::D_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const override
      {
      }

      virtual gmshfem::function::ExecutionTreeWithDegreeAndLeaves< typename T_Op::D_Scalar, T_Op::D_Degree > *copy() const override
      {
        if(_i == -1 || _j == -1) {
          InterfaceNullaryNode< T_Op > *cp = new InterfaceNullaryNode< T_Op >(_op);
          if(this->_memorize) cp->memorize();
          return cp;
        }
        gmshfem::function::NullaryNode< typename T_Op::D_GmshFemOp > *cp = new gmshfem::function::NullaryNode< typename T_Op::D_GmshFemOp >(_op.gmshFemOp(_i, _j));
        if(this->_memorize) cp->memorize();
        return cp;
      }

    };
  
  
  } // namespace function


} // namespace gmshddm

#include "nullaryOperationsDDM.h"


#endif // H_INTERFACENULLARYNODE
