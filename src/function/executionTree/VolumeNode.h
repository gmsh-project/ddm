#ifndef H_VOLUMENODE
#define H_VOLUMENODE

namespace gmshddm
{


  namespace function
  {

    class VolumeNode
    {
     protected:
      mutable int _i;

     public:
      VolumeNode() :
        _i(-1)
      {
      }

      VolumeNode(const VolumeNode &other) :
        _i(other._i)
      {
      }

      virtual ~VolumeNode()
      {
      }

      virtual void setI(const int i) const
      {
        _i = i;
      }

    };
  
  
  } // namespace function


} // namespace gmshddm


#endif // H_VOLUMENODE
