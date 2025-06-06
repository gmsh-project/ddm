// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#ifndef H_GMSHDDM_INTERFACEFIELD
#define H_GMSHDDM_INTERFACEFIELD

#include "Interface.h"
#include "InterfaceFieldInterface.h"

#include <gmshfem/FieldInterface.h>
#include <string>
#include <unordered_map>
#include <vector>


namespace gmshddm
{


  namespace field
  {

    // Used to not have to deal with copy and move because I can't make it work fast enough
    // Not the C++ way but I really don't want to deal with it right now
    template< class T_Scalar, gmshfem::field::Form T_Form >
    class ParrallelMapManager
    {
      private:
        std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > >* _fieldArray;
        std::vector< std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > > _fields;
        unsigned int _numOfFields;
        bool _useVector; // If true, use vector, if false, use array

      public:
        ParrallelMapManager(); // Default -> use vector
        ParrallelMapManager(const std::vector< gmshfem::field::Field< T_Scalar, T_Form > > &fields);
        ~ParrallelMapManager();
        gmshfem::field::Field< T_Scalar, T_Form > &operator[](const unsigned int i);
        const gmshfem::field::Field< T_Scalar, T_Form > &operator[](const unsigned int i) const;
        size_t size() const;

        // Emulate vector-like behavior so that we can use it in SubdomainField "plug and play"
        const std::vector< std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > > &fields() const {
          if (_useVector) {
            return _fields;
          } else {
            throw gmshfem::common::Exception("Cannot access fields in ParrallelMapManager using array");
          }
        }
        void push_back(const std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > &field) {
          if (_useVector) {
            _fields.push_back(field);
          } else {
            throw gmshfem::common::Exception("Cannot push back field in ParrallelMapManager using array");
          }
        }
        void resize(size_t newSize) {
          if (_useVector) {
            _fields.resize(newSize);
          } else {
            throw gmshfem::common::Exception("Cannot resize ParrallelMapManager using array");
          }
        }
        std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > &operator()(const unsigned int i) const {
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

        std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > &operator()(const unsigned int i) {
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
    class InterfaceField : public InterfaceFieldInterface< T_Scalar >
    {
      std::vector< std::unordered_map< unsigned int, gmshfem::field::Field< T_Scalar, T_Form > > > _fields;

     public:
      InterfaceField();
      InterfaceField(const std::string &name, const domain::Interface &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const unsigned int degree = 1);
      InterfaceField(const std::string &name, const domain::Interface &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const std::vector< unsigned int > &degree);
      InterfaceField(const std::string &name, const domain::Interface &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const std::vector< std::vector< unsigned int > > &degree);
      InterfaceField(const InterfaceField< T_Scalar, T_Form > &other);
      InterfaceField(InterfaceField< T_Scalar, T_Form > &&other);
      ~InterfaceField();

      InterfaceField &operator=(const InterfaceField< T_Scalar, T_Form > &other);

      gmshfem::field::Form form() const;
      std::vector< unsigned int > neighbors(unsigned int i) const override;
      bool isDefined(const unsigned int i, const unsigned int j) const override;
      const gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i, const unsigned int j) const override;
      gmshfem::field::Field< T_Scalar, T_Form > &operator()(const unsigned int i, const unsigned int j) override;
    };


  } // namespace field


} // namespace gmshddm


#endif // H_GMSHDDM_INTERFACEFIELD
