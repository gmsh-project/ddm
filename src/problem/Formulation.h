#ifndef H_GMSHDDM_FORMULATION
#define H_GMSHDDM_FORMULATION

#include "InterfaceField.h"
#include "SubdomainField.h"

#include <gmshfem/Formulation.h>
#include <unordered_map>
#include <vector>

typedef struct _p_Mat *Mat;
typedef struct _p_Vec *Vec;
typedef struct _p_KSP *KSP;

namespace gmshddm
{


  namespace problem
  {

    template< class T_Scalar >
    static int MatVectProduct(Mat A, Vec X, Vec Y);

    template< class T_Scalar >
    static int kspPrint(KSP ksp, int it, double rnorm, void *mctx);

    template< class T_Scalar >
    class Formulation
    {
     private:
      const std::string _name;
      std::vector< gmshfem::problem::Formulation< T_Scalar > * > _volume;
      std::vector< std::unordered_map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > _surface;
      std::unordered_map< field::InterfaceFieldInterface< T_Scalar > *, field::InterfaceFieldInterface< T_Scalar > * > _interfaceFields;
      std::unordered_map< unsigned int, std::vector< unsigned int > > _interfaceMapping;
      gmshfem::algebra::Vector< T_Scalar > _rhs;
      std::vector< gmshfem::scalar::Precision< T_Scalar > > _absoluteResidual;
      std::vector< gmshfem::scalar::Precision< T_Scalar > > _relativeResidual;
      bool _physicalCommutator;
      bool _artificialCommutator;
      bool _IA;

     protected:
      void _runIterationOperations(const unsigned int iteration, const gmshfem::scalar::Precision< T_Scalar > rnorm);
      gmshfem::algebra::Vector< T_Scalar > _sortDofValues(const gmshfem::algebra::Vector< T_Scalar > &vector, const unsigned int fieldTag);
      void _fillG(const T_Scalar *array);

     public:
      Formulation(const std::string &name, const std::vector< std::vector< unsigned int > > &topology);
      Formulation(const std::string &name, const std::vector< gmshfem::problem::Formulation< T_Scalar > * > &volume, const std::vector< std::unordered_map< unsigned int, gmshfem::problem::Formulation< T_Scalar > * > > &surface);
      ~Formulation();

      template< class T_Class >
      void setParameter(const std::string &name, const T_Class &parameter)
      {
        for(std::size_t i = 0; i < _volume.size(); ++i) {
          _volume[i]->setParameter(name, parameter);
        }
        for(std::size_t i = 0; i < _surface.size(); ++i) {
          for(auto it = _surface[i].begin(); it != _surface[i].end(); ++it) {
            it->second->setParameter(name, parameter);
          }
        }
      }

      const gmshfem::function::ScalarFunction< T_Scalar > physicalSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);
      const gmshfem::function::VectorFunction< T_Scalar > physicalSource(const gmshfem::function::VectorFunction< T_Scalar > &f);
      const gmshfem::function::ScalarFunction< T_Scalar > artificialSource(const gmshfem::function::ScalarFunction< T_Scalar > &f);
      const gmshfem::function::VectorFunction< T_Scalar > artificialSource(const gmshfem::function::VectorFunction< T_Scalar > &f);

      void addInterfaceField(field::InterfaceFieldInterface< T_Scalar > &interfaceField);

      gmshfem::problem::Formulation< T_Scalar > &operator()(unsigned int i);
      gmshfem::problem::Formulation< T_Scalar > &operator()(unsigned int i, unsigned int j);

      gmshfem::common::Timer pre();

      gmshfem::common::Timer solve(const std::string &solver, const double tolerance = 1e-6, const int iterMax = 1000);
      gmshfem::algebra::MatrixCCS< T_Scalar > computeMatrix();

      const gmshfem::algebra::Vector< T_Scalar > &getRHS() const;

      std::vector< gmshfem::scalar::Precision< T_Scalar > > absoluteResidual() const;
      std::vector< gmshfem::scalar::Precision< T_Scalar > > relativeResidual() const;

      friend int MatVectProduct< T_Scalar >(Mat A, Vec X, Vec Y);
      friend int kspPrint< T_Scalar >(KSP ksp, int it, double rnorm, void *mctx);
    };


  } // namespace problem


} // namespace gmshddm

#endif // H_GMSHDDM_FORMULATION
