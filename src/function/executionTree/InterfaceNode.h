#ifndef H_INTERFACENODE
#define H_INTERFACENODE

namespace gmshddm
{


  namespace function
  {

    class InterfaceNode
    {
     protected:
      mutable int _i;
      mutable int _j;

     public:
      InterfaceNode() :
        _i(-1), _j(-1)
      {
      }

      InterfaceNode(const InterfaceNode &other) :
        _i(other._i), _j(other._j)
      {
      }

      virtual ~InterfaceNode()
      {
      }

      virtual void setIJ(const int i, const int j) const
      {
        _i = i;
        _j = j;
      }

    };
  
  
  } // namespace function


} // namespace gmshddm


#endif // H_INTERFACENODE
