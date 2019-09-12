#ifndef H_VOLUMENULLARYNODE
#define H_VOLUMENULLARYNODE

#include "VolumeNode.h"

#include <complex>
#include <vector>

namespace gmshddm
{


  namespace function
  {

    template< class T_Op >
    class VolumeNullaryNode final : public gmshfem::function::ExecutionTreeWithDegreeAndLeaves< typename T_Op::D_Scalar, T_Op::D_Degree >, public VolumeNode
    {
     private:
      T_Op _op;

     public:
      VolumeNullaryNode() :
        VolumeNode(), _op()
      {
      }

      VolumeNullaryNode(const T_Op &other) :
        VolumeNode(), _op(other)
      {
      }

      virtual ~VolumeNullaryNode()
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
        if(_i == -1) {
          VolumeNullaryNode< T_Op > *cp = new VolumeNullaryNode< T_Op >(_op);
          if(this->_memorize) cp->memorize();
          return cp;
        }
        gmshfem::function::NullaryNode< typename T_Op::D_GmshFemOp > *cp = new gmshfem::function::NullaryNode< typename T_Op::D_GmshFemOp >(_op.gmshFemOp(_i));
        if(this->_memorize) cp->memorize();
        return cp;
      }

    };
  
  
  } // namespace function


} // namespace gmshddm

#include "nullaryOperationsDDM.h"

#endif // H_VOLUMENULLARYNODE
