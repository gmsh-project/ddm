// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_SUBDOMAINFIELD
#define H_GMSHDDM_SUBDOMAINFIELD

#include "Subdomain.h"

#include <gmshfem/FieldInterface.h>
#include <functional>
#include <string>
#include <vector>


namespace gmshddm
{


  namespace field
  {

    // Used to not have to deal with copy and move because I can't make it work fast enough
    // Not the C++ way but I really don't want to deal with it right now
    template< class T_Scalar, gmshfem::field::Form T_Form >
    class ParrallelFieldManager
    {
      private:
        gmshfem::field::Field< T_Scalar, T_Form >* _fieldArray;
        std::vector< gmshfem::field::Field< T_Scalar, T_Form > > _fields;
        unsigned int _numOfFields;
        bool _useVector; // If true, use vector, if false, use array

      public:
        ParrallelFieldManager(); // Default -> use vector
        ParrallelFieldManager(unsigned int numOfFields, std::string name, const domain::Subdomain &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const unsigned int degree);
        ParrallelFieldManager(const std::vector< gmshfem::field::Field< T_Scalar, T_Form > > &fields);
        ~ParrallelFieldManager();
        gmshfem::field::Field< T_Scalar, T_Form > &operator[](const unsigned int i);
        const gmshfem::field::Field< T_Scalar, T_Form > &operator[](const unsigned int i) const;
        size_t size() const;

        // Emulate vector-like behavior so that we can use it in SubdomainField "plug and play"
        const std::vector< gmshfem::field::Field< T_Scalar, T_Form > > &fields() const {
          if (_useVector) {
            return _fields;
          } else {
            throw gmshfem::common::Exception("Cannot access fields in ParrallelFieldManager using array");
          }
        }
        void push_back(const gmshfem::field::Field< T_Scalar, T_Form > &field) {
          if (_useVector) {
            _fields.push_back(field);
          } else {
            throw gmshfem::common::Exception("Cannot push back field in ParrallelFieldManager using array");
          }
        }
        void resize(size_t newSize) {
          if (_useVector) {
            _fields.resize(newSize);
          } else {
            throw gmshfem::common::Exception("Cannot resize ParrallelFieldManager using array");
          }
        }
        gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i) const {
          if (_useVector) {
            if (i >= _fields.size()) {
              throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field manager");
            }
            return _fields[i];
          } else {
            if (i >= _numOfFields) {
              throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field manager");
            }
            return _fieldArray[i];
          }
        }

        gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i) {
          if (_useVector) {
            if (i >= _fields.size()) {
              throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field manager");
            }
            return _fields[i];
          } else {
            if (i >= _numOfFields) {
              throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field manager");
            }
            return _fieldArray[i];
          }
        }
    };

    template< class T_Scalar, gmshfem::field::Form T_Form >
    class SubdomainField
    {
     private:
      std::string _name;
      ParrallelFieldManager< T_Scalar, T_Form > _fields;

     public:
      SubdomainField();
      SubdomainField(const std::string &name, const domain::Subdomain &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const unsigned int degree = 1);
      SubdomainField(const std::string &name, const std::vector< gmshfem::field::Field< T_Scalar, T_Form > > &fields);
      SubdomainField(const SubdomainField< T_Scalar, T_Form > &other);
      SubdomainField(SubdomainField< T_Scalar, T_Form > &&other);
      ~SubdomainField();

      SubdomainField &operator=(const SubdomainField< T_Scalar, T_Form > &other);

      gmshfem::field::Form form() const;
      unsigned long long size() const;

      const gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i) const;
      gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i);

      gmshfem::function::PiecewiseFunction< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value > buildUnifiedField() const;
      gmshfem::domain::Domain getLocalDomain() const;

      void save(gmshddm::domain::Subdomain, const std::string);
      // nSteps steps in one file (e.g. one per source): loadStep(s) must load step s into the fields
      void save(gmshddm::domain::Subdomain, const std::string, const unsigned nSteps, const std::function< void(unsigned) > &loadStep);
      // Former save: ElementNodeData (one value per element node)
      void saveElementsNode(gmshddm::domain::Subdomain, const std::string);
    };


  } // namespace field


} // namespace gmshddm


#endif // H_GMSHDDM_SUBDOMAINFIELD
