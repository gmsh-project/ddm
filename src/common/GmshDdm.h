#ifndef H_GMSHDDM_GMSHDDM
#define H_GMSHDDM_GMSHDDM

#include <string>

namespace gmshfem
{
  namespace common
  {
    class GmshFem;
  }
} // namespace gmshfem

namespace gmshddm
{


  namespace common
  {
  

    class GmshDdm
    {
     private:
      gmshfem::common::GmshFem *_gmshFem;

     public:
      GmshDdm(int argc, char **argv);
      ~GmshDdm();

      void setVerbosity(const int verbose);

      void userDefinedParameter(int &value, const std::string &name) const;
      void userDefinedParameter(double &value, const std::string &name) const;
      void userDefinedParameter(float &value, const std::string &name) const;
      void userDefinedParameter(std::string &value, const std::string &name) const;
      void userDefinedParameter(bool &value, const std::string &name) const;
    };
    
    
    // Functions
    unsigned int getMPISize();
    unsigned int getMPIRank();
    bool isItMySubdomain(const unsigned int iDom);
    unsigned int rankOfSubdomain(const unsigned int iDom);


  } // namespace common


} // namespace gmshddm

#endif // H_GMSHDDM_GMSHDDM
