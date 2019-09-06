#ifndef H_NULLARYOPERATIONS
#define H_NULLARYOPERATIONS

namespace Functions
{


  /*
   *  XInterfaceDomain
   */

  template< class T_Scalar >
  class XInterfaceDomain final : public NullaryOperation< T_Scalar, Degree::Degree0 >
  {
   private:
    const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > _domain;
  
   public:
    XInterfaceDomain(const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain) :
      _domain(domain)
    {
    }

    XInterfaceDomain(const XInterfaceDomain &other) :
      NullaryOperation< T_Scalar, Degree::Degree0 >(other), _domain(other._domain)
    {
    }

    void operator()(std::vector< typename MathObject< T_Scalar, Degree::Degree0 >::Object > &values, const std::vector< Scalar::Precision< T_Scalar > > &points, const std::vector< Scalar::Precision< T_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const
    {
    }

    bool isConstant() const
    {
      return true;
    }
  };

  /*
   *  YInterfaceDomain
   */

  template< class T_Scalar >
  class YInterfaceDomain final : public NullaryOperation< T_Scalar, Degree::Degree0 >
  {
   private:
    const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > _domain;
  
   public:
    YInterfaceDomain(const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain) :
      _domain(domain)
    {
    }

    YInterfaceDomain(const YInterfaceDomain &other) :
      NullaryOperation< T_Scalar, Degree::Degree0 >(other), _domain(other._domain)
    {
    }

    void operator()(std::vector< typename MathObject< T_Scalar, Degree::Degree0 >::Object > &values, const std::vector< Scalar::Precision< T_Scalar > > &points, const std::vector< Scalar::Precision< T_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const
    {
    }

    bool isConstant() const
    {
      return true;
    }
  };

  /*
   *  ZInterfaceDomain
   */

  template< class T_Scalar >
  class ZInterfaceDomain final : public NullaryOperation< T_Scalar, Degree::Degree0 >
  {
   private:
    const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > _domain;
  
   public:
    ZInterfaceDomain(const Topology::DDMInterfaceDomain< Scalar::Precision< T_Scalar > > &domain) :
      _domain(domain)
    {
    }

    ZInterfaceDomain(const ZInterfaceDomain &other) :
      NullaryOperation< T_Scalar, Degree::Degree0 >(other), _domain(other._domain)
    {
    }

    void operator()(std::vector< typename MathObject< T_Scalar, Degree::Degree0 >::Object > &values, const std::vector< Scalar::Precision< T_Scalar > > &points, const std::vector< Scalar::Precision< T_Scalar > > &gaussPoints, const int elementType, const std::pair< int, int > &entity) const
    {
    }

    bool isConstant() const
    {
      return true;
    }
  };


} // namespace Functions


#endif // H_NULLARYOPERATIONS
