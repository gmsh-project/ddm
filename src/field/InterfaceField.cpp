// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "InterfaceField.h"

#include <gmshfem/Exception.h>

namespace gmshddm
{


  namespace field
  {

    template< class T_Scalar, gmshfem::field::Form T_Form >
    ParrallelMapManager< T_Scalar, T_Form >::ParrallelMapManager() :
      _fieldArray(nullptr), _numOfFields(0), _useVector(true)
    {
      // Default constructor, use vector
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    ParrallelMapManager< T_Scalar, T_Form >::ParrallelMapManager(const std::vector< gmshfem::field::Field< T_Scalar, T_Form > > &fields) :
      _fieldArray(nullptr), _fields(fields), _numOfFields(fields.size()), _useVector(true)
    {
      if(_numOfFields == 0) {
        throw gmshfem::common::Exception("Trying to create a field manager with no fields");
      }
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    ParrallelMapManager< T_Scalar, T_Form >::~ParrallelMapManager()
    {
      for(size_t i = 0; i < _numOfFields; ++i) {
        _fieldArray[i].~Field< T_Scalar, T_Form >();
      }
      delete[] _fieldArray;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Field< T_Scalar, T_Form >& ParrallelMapManager< T_Scalar, T_Form >::operator[](const unsigned int i)
    {
      if (_useVector) {
        if(i >= _fields.size()) {
          throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field manager");
        }
        return _fields[i];
      } else {
        if(i >= _numOfFields) {
          throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field manager");
        }
        return _fieldArray[i];
      }
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    const gmshfem::field::Field< T_Scalar, T_Form >& ParrallelMapManager< T_Scalar, T_Form >::operator[](const unsigned int i) const
    {
      if (_useVector) {
        if(i >= _fields.size()) {
          throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field manager");
        }
        return _fields[i];
      } else {
        if(i >= _numOfFields) {
          throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field manager");
        }
        return _fieldArray[i];
      }
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    size_t ParrallelMapManager< T_Scalar, T_Form >::size() const
    {
      return _numOfFields;
    }


    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::InterfaceField() :
      InterfaceFieldInterface< T_Scalar >(), _fields()
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::InterfaceField(const std::string &name, const domain::Interface &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const unsigned int degree) :
      InterfaceFieldInterface< T_Scalar >(name), _fields(domains.numberOfSubdomains())
    {
      std::cout << "Ici" << std::endl;
#ifdef DDMGPU
#pragma omp parallel for
#endif
      for(auto i = 0U; i < domains.numberOfSubdomains(); ++i) {
        for(auto it = domains[i].begin(); it != domains[i].end(); ++it) {
          //std::cout << "Inserting field " << this->_name + "_" + std::to_string(i) + "_" + std::to_string(it->first) << std::endl;
          _fields[i].try_emplace(it->first, this->_name + "_" + std::to_string(i) + "_" + std::to_string(it->first), it->second, type, degree);
        }
      }
      std::cout << "Ici done" << std::endl;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::InterfaceField(const std::string &name, const domain::Interface &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const std::vector< unsigned int > &degree) :
      InterfaceFieldInterface< T_Scalar >(name), _fields(domains.numberOfSubdomains())
    {
      std::cout << "Ici2" << std::endl;
      if(domains.numberOfSubdomains() > degree.size()) {
        throw gmshfem::common::Exception("Wrong size of degree");
      }
      for(unsigned int i = 0; i < domains.numberOfSubdomains(); ++i) {
        for(auto it = domains[i].begin(); it != domains[i].end(); ++it) {
          _fields[i].try_emplace(it->first, this->_name + "_" + std::to_string(i) + "_" + std::to_string(it->first), it->second, type, degree[i]);
        }
      }
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::InterfaceField(const std::string &name, const domain::Interface &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const std::vector< std::vector< unsigned int > > &degree) :
      InterfaceFieldInterface< T_Scalar >(name), _fields(domains.numberOfSubdomains())
    {
      std::cout << "Ici3" << std::endl;
      if(domains.numberOfSubdomains() > degree.size()) {
        throw gmshfem::common::Exception("Wrong size of degree");
      }
      for(unsigned int i = 0; i < domains.numberOfSubdomains(); ++i) {
        for(auto it = domains[i].begin(); it != domains[i].end(); ++it) {
          _fields[i].try_emplace(it->first, this->_name + "_" + std::to_string(i) + "_" + std::to_string(it->first), it->second, type, degree[i][it->first]);
        }
      }
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::InterfaceField(const InterfaceField< T_Scalar, T_Form > &other) :
      InterfaceFieldInterface< T_Scalar >(other._name), _fields(other._fields)
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::InterfaceField(InterfaceField< T_Scalar, T_Form > &&other) :
      InterfaceFieldInterface< T_Scalar >(other._name), _fields(std::move(other._fields))
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form > &InterfaceField< T_Scalar, T_Form >::operator=(const InterfaceField< T_Scalar, T_Form > &other)
    {
      this->_name = other._name;
      _fields = other._fields;
      return *this;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    InterfaceField< T_Scalar, T_Form >::~InterfaceField()
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Form InterfaceField< T_Scalar, T_Form >::form() const
    {
      return T_Form;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    std::vector< unsigned int > InterfaceField< T_Scalar, T_Form >::neighbors(unsigned int i) const
    {
     std::vector< unsigned int > ret;
      for(auto it = _fields[i].begin(); it != _fields[i].end(); ++it) {
        ret.push_back(it->first);
      }
      return ret;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    bool InterfaceField< T_Scalar, T_Form >::isDefined(const unsigned int i, const unsigned int j) const
    {
      auto it = _fields[i].find(j);
      if(it == _fields[i].end()) {
        return false;
      }
      return true;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    const gmshfem::field::Field< T_Scalar, T_Form > &InterfaceField< T_Scalar, T_Form >::operator()(const unsigned int i, const unsigned int j) const
    {
      if(i >= _fields.size()) {
        throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ", " + std::to_string(j) + ") of field '" + this->_name + "'");
      }
      auto it = _fields[i].find(j);
      if(it == _fields[i].end()) {
        throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ", " + std::to_string(j) + ") of field '" + this->_name + "'");
      }

      return it->second;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Field< T_Scalar, T_Form > &InterfaceField< T_Scalar, T_Form >::operator()(const unsigned int i, const unsigned int j)
    {
      if(i >= _fields.size()) {
        throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ", " + std::to_string(j) + ") of field '" + this->_name + "'");
      }
      auto it = _fields[i].find(j);
      if(it == _fields[i].end()) {
        throw gmshfem::common::Exception("Try to access field(" + std::to_string(i) + ", " + std::to_string(j) + ") of field '" + this->_name + "'");
      }

      return it->second;
    }


    template class InterfaceField< std::complex< double >, gmshfem::field::Form::Form0 >;
    template class InterfaceField< std::complex< double >, gmshfem::field::Form::Form1 >;
    template class InterfaceField< std::complex< double >, gmshfem::field::Form::Form2 >;
    template class InterfaceField< std::complex< double >, gmshfem::field::Form::Form3 >;

    template class InterfaceField< double, gmshfem::field::Form::Form0 >;
    template class InterfaceField< double, gmshfem::field::Form::Form1 >;
    template class InterfaceField< double, gmshfem::field::Form::Form2 >;
    template class InterfaceField< double, gmshfem::field::Form::Form3 >;


    template class InterfaceField< std::complex< float >, gmshfem::field::Form::Form0 >;
    template class InterfaceField< std::complex< float >, gmshfem::field::Form::Form1 >;
    template class InterfaceField< std::complex< float >, gmshfem::field::Form::Form2 >;
    template class InterfaceField< std::complex< float >, gmshfem::field::Form::Form3 >;

    template class InterfaceField< float, gmshfem::field::Form::Form0 >;
    template class InterfaceField< float, gmshfem::field::Form::Form1 >;
    template class InterfaceField< float, gmshfem::field::Form::Form2 >;
    template class InterfaceField< float, gmshfem::field::Form::Form3 >;


  } // namespace field


} // namespace gmshddm
