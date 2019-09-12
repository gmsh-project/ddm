#ifndef H_NULLARYOPERATIONSDDM
#define H_NULLARYOPERATIONSDDM

namespace gmshddm
{


  namespace function
  {


    /*
     *  XInterfaceDomain
     */

    template< class T_Scalar >
    class XInterfaceDomain final : public gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >
    {
     private:
      const domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > _domain;
    
     public:
      typedef gmshfem::function::Value< T_Scalar, gmshfem::Degree::Degree0 > D_GmshFemOp;
    
      XInterfaceDomain(const domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain) :
        _domain(domain)
      {
      }

      XInterfaceDomain(const XInterfaceDomain &other) :
        gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >(other), _domain(other._domain)
      {
      }

      void operator()(std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object > &values, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &points, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const
      {
      }

      bool isConstant() const
      {
        return true;
      }
    
      D_GmshFemOp gmshFemOp(const int i, const int j) const
      {
        gmshfem::domain::Domain< gmshfem::scalar::Precision< T_Scalar > > domain = _domain[i].at(j);
        if(domain.numberOfEntities() == 0) {
          gmshfem::msg::warning << "To return the coordinate of a domain, it must constains an entity. Otherwise, the value is set to 0." << gmshfem::msg::endl;
          return D_GmshFemOp(0.);
        }
        std::vector< double > xMinAll, xMaxAll;
        double xMin = 0., yMin = 0., zMin = 0., xMax = 0., yMax = 0., zMax = 0.;
        for(auto it = domain.cbegin(); it != domain.cend(); ++it) {
          gmsh::model::getBoundingBox(it->first, it->second, xMin, yMin, zMin, xMax, yMax, zMax);
          xMinAll.push_back(xMin);
          xMaxAll.push_back(xMax);
        }
        auto min = std::min_element(xMinAll.begin(),xMinAll.end());
        auto max = std::max_element(xMaxAll.begin(),xMaxAll.end());
        if(*min != *max) {
          gmshfem::msg::warning << "The x-coordinate of entity(ies) is not constant. The value returned is equal to the center of there bounding box." << gmshfem::msg::endl;
        }
        return D_GmshFemOp((*min + *max) / 2.);
      }
    };
  
    /*
     *  XVolumeDomain
     */

    template< class T_Scalar >
    class XVolumeDomain final : public gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >
    {
     private:
      const domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > _domain;
    
     public:
      typedef gmshfem::function::Value< T_Scalar, gmshfem::Degree::Degree0 > D_GmshFemOp;
    
      XVolumeDomain(const domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > &domain) :
        _domain(domain)
      {
      }

      XVolumeDomain(const XVolumeDomain &other) :
        gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >(other), _domain(other._domain)
      {
      }

      void operator()(std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object > &values, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &points, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const
      {
      }

      bool isConstant() const
      {
        return true;
      }
    
      D_GmshFemOp gmshFemOp(const int i) const
      {
        gmshfem::domain::Domain< gmshfem::scalar::Precision< T_Scalar > > domain = _domain[i];
        if(domain.numberOfEntities() == 0) {
          gmshfem::msg::warning << "To return the coordinate of a domain, it must constains an entity. Otherwise, the value is set to 0." << gmshfem::msg::endl;
          return D_GmshFemOp(0.);
        }
        std::vector< double > xMinAll, xMaxAll;
        double xMin = 0., yMin = 0., zMin = 0., xMax = 0., yMax = 0., zMax = 0.;
        for(auto it = domain.cbegin(); it != domain.cend(); ++it) {
          gmsh::model::getBoundingBox(it->first, it->second, xMin, yMin, zMin, xMax, yMax, zMax);
          xMinAll.push_back(xMin);
          xMaxAll.push_back(xMax);
        }
        auto min = std::min_element(xMinAll.begin(),xMinAll.end());
        auto max = std::max_element(xMaxAll.begin(),xMaxAll.end());
        if(*min != *max) {
          gmshfem::msg::warning << "The x-coordinate of entity(ies) is not constant. The value returned is equal to the center of there bounding box." << gmshfem::msg::endl;
        }
        return D_GmshFemOp((*min + *max) / 2.);
      }
    };

    /*
     *  YInterfaceDomain
     */

    template< class T_Scalar >
    class YInterfaceDomain final : public gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >
    {
     private:
      const domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > _domain;
    
     public:
      typedef gmshfem::function::Value< T_Scalar, gmshfem::Degree::Degree0 > D_GmshFemOp;
    
      YInterfaceDomain(const domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain) :
        _domain(domain)
      {
      }

      YInterfaceDomain(const YInterfaceDomain &other) :
        gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >(other), _domain(other._domain)
      {
      }

      void operator()(std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object > &values, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &points, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const
      {
      }

      bool isConstant() const
      {
        return true;
      }
    
      D_GmshFemOp gmshFemOp(const int i, const int j) const
      {
        gmshfem::domain::Domain< gmshfem::scalar::Precision< T_Scalar > > domain = _domain[i].at(j);
        if(domain.numberOfEntities() == 0) {
          gmshfem::msg::warning << "To return the coordinate of a domain, it must constains an entity. Otherwise, the value is set to 0." << gmshfem::msg::endl;
          return D_GmshFemOp(0.);
        }
        std::vector< double > yMinAll, yMaxAll;
        double xMin = 0., yMin = 0., zMin = 0., xMax = 0., yMax = 0., zMax = 0.;
        for(auto it = domain.cbegin(); it != domain.cend(); ++it) {
          gmsh::model::getBoundingBox(it->first, it->second, xMin, yMin, zMin, xMax, yMax, zMax);
          yMinAll.push_back(yMin);
          yMaxAll.push_back(yMax);
        }
        auto min = std::min_element(yMinAll.begin(),yMinAll.end());
        auto max = std::max_element(yMaxAll.begin(),yMaxAll.end());
        if(*min != *max) {
          gmshfem::msg::warning << "The y-coordinate of entity(ies) is not constant. The value returned is equal to the center of there bounding box." << gmshfem::msg::endl;
        }
        return D_GmshFemOp((*min + *max) / 2.);
      }
    };
  
    /*
     *  YVolumeDomain
     */

    template< class T_Scalar >
    class YVolumeDomain final : public gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >
    {
     private:
      const domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > _domain;
    
     public:
      typedef gmshfem::function::Value< T_Scalar, gmshfem::Degree::Degree0 > D_GmshFemOp;
    
      YVolumeDomain(const domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > &domain) :
        _domain(domain)
      {
      }

      YVolumeDomain(const YVolumeDomain &other) :
        gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >(other), _domain(other._domain)
      {
      }

      void operator()(std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object > &values, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &points, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const
      {
      }

      bool isConstant() const
      {
        return true;
      }
    
      D_GmshFemOp gmshFemOp(const int i) const
      {
        gmshfem::domain::Domain< gmshfem::scalar::Precision< T_Scalar > > domain = _domain[i];
        if(domain.numberOfEntities() == 0) {
          gmshfem::msg::warning << "To return the coordinate of a domain, it must constains an entity. Otherwise, the value is set to 0." << gmshfem::msg::endl;
          return D_GmshFemOp(0.);
        }
        std::vector< double > yMinAll, yMaxAll;
        double xMin = 0., yMin = 0., zMin = 0., xMax = 0., yMax = 0., zMax = 0.;
        for(auto it = domain.cbegin(); it != domain.cend(); ++it) {
          gmsh::model::getBoundingBox(it->first, it->second, xMin, yMin, zMin, xMax, yMax, zMax);
          yMinAll.push_back(yMin);
          yMaxAll.push_back(yMax);
        }
        auto min = std::min_element(yMinAll.begin(),yMinAll.end());
        auto max = std::max_element(yMaxAll.begin(),yMaxAll.end());
        if(*min != *max) {
          gmshfem::msg::warning << "The y-coordinate of entity(ies) is not constant. The value returned is equal to the center of there bounding box." << gmshfem::msg::endl;
        }
        return D_GmshFemOp((*min + *max) / 2.);
      }
    };

    /*
     *  ZInterfaceDomain
     */

    template< class T_Scalar >
    class ZInterfaceDomain final : public gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >
    {
     private:
      const domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > _domain;
    
     public:
      typedef gmshfem::function::Value< T_Scalar, gmshfem::Degree::Degree0 > D_GmshFemOp;
    
      ZInterfaceDomain(const domain::InterfaceDomain< gmshfem::scalar::Precision< T_Scalar > > &domain) :
        _domain(domain)
      {
      }

      ZInterfaceDomain(const ZInterfaceDomain &other) :
        gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >(other), _domain(other._domain)
      {
      }

      void operator()(std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object > &values, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &points, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const
      {
      }

      bool isConstant() const
      {
        return true;
      }
    
      D_GmshFemOp gmshFemOp(const int i, const int j) const
      {
        gmshfem::domain::Domain< gmshfem::scalar::Precision< T_Scalar > > domain = _domain[i].at(j);
        if(domain.numberOfEntities() == 0) {
          gmshfem::msg::warning << "To return the coordinate of a domain, it must constains an entity. Otherwise, the value is set to 0." << gmshfem::msg::endl;
          return D_GmshFemOp(0.);
        }
        std::vector< double > zMinAll, zMaxAll;
        double xMin = 0., yMin = 0., zMin = 0., xMax = 0., yMax = 0., zMax = 0.;
        for(auto it = domain.cbegin(); it != domain.cend(); ++it) {
          gmsh::model::getBoundingBox(it->first, it->second, xMin, yMin, zMin, xMax, yMax, zMax);
          zMinAll.push_back(zMin);
          zMaxAll.push_back(zMax);
        }
        auto min = std::min_element(zMinAll.begin(),zMinAll.end());
        auto max = std::max_element(zMaxAll.begin(),zMaxAll.end());
        if(*min != *max) {
          gmshfem::msg::warning << "The z-coordinate of entity(ies) is not constant. The value returned is equal to the center of there bounding box." << gmshfem::msg::endl;
        }
        return D_GmshFemOp((*min + *max) / 2.);
      }
    };
  
    /*
     *  ZVolumeDomain
     */

    template< class T_Scalar >
    class ZVolumeDomain final : public gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >
    {
     private:
      const domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > _domain;
    
     public:
      typedef gmshfem::function::Value< T_Scalar, gmshfem::Degree::Degree0 > D_GmshFemOp;
    
      ZVolumeDomain(const domain::VolumeDomain< gmshfem::scalar::Precision< T_Scalar > > &domain) :
        _domain(domain)
      {
      }

      ZVolumeDomain(const ZVolumeDomain &other) :
        gmshfem::function::NullaryOperation< T_Scalar, gmshfem::Degree::Degree0 >(other), _domain(other._domain)
      {
      }

      void operator()(std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::Degree::Degree0 >::Object > &values, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &points, const std::vector< gmshfem::scalar::Precision< T_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const
      {
      }

      bool isConstant() const
      {
        return true;
      }
    
      D_GmshFemOp gmshFemOp(const int i) const
      {
        gmshfem::domain::Domain< gmshfem::scalar::Precision< T_Scalar > > domain = _domain[i];
        if(domain.numberOfEntities() == 0) {
          gmshfem::msg::warning << "To return the coordinate of a domain, it must constains an entity. Otherwise, the value is set to 0." << gmshfem::msg::endl;
          return D_GmshFemOp(0.);
        }
        std::vector< double > zMinAll, zMaxAll;
        double xMin = 0., yMin = 0., zMin = 0., xMax = 0., yMax = 0., zMax = 0.;
        for(auto it = domain.cbegin(); it != domain.cend(); ++it) {
          gmsh::model::getBoundingBox(it->first, it->second, xMin, yMin, zMin, xMax, yMax, zMax);
          zMinAll.push_back(zMin);
          zMaxAll.push_back(zMax);
        }
        auto min = std::min_element(zMinAll.begin(),zMinAll.end());
        auto max = std::max_element(zMaxAll.begin(),zMaxAll.end());
        if(*min != *max) {
          gmshfem::msg::warning << "The z-coordinate of entity(ies) is not constant. The value returned is equal to the center of there bounding box." << gmshfem::msg::endl;
        }
        return D_GmshFemOp((*min + *max) / 2.);
      }
    };


  } // namespace function


} // namespace gmshddm


#endif // H_NULLARYOPERATIONSDDM
