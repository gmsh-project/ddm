// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "SubdomainField.h"

#include "Options.h"

#include <gmshfem/Exception.h>
#include <gmshfem/Post.h>
#include <gmshfem/SaveFunction.h>
#include <algorithm>
#include <unordered_map>
#include <functional>
#include <string>
#include "MPIInterface.h"

#include <gmsh.h>


namespace gmshddm
{


  namespace field
  {

    template< class T_Scalar, gmshfem::field::Form T_Form >
    ParrallelFieldManager< T_Scalar, T_Form >::ParrallelFieldManager() :
      _fieldArray(nullptr), _numOfFields(0), _useVector(true)
    {
      // Default constructor, use vector
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    ParrallelFieldManager< T_Scalar, T_Form >::ParrallelFieldManager(unsigned int numOfFields, std::string name, const domain::Subdomain &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const unsigned int degree) {
      _useVector = false;
      void *raw_memory = operator new[](numOfFields * sizeof(gmshfem::field::Field< T_Scalar, T_Form >));
      _fieldArray = static_cast<gmshfem::field::Field< T_Scalar, T_Form > *>(raw_memory);
      _numOfFields = numOfFields;
      std::vector<int> elementTypes;
      gmsh::model::mesh::getElementTypes(elementTypes);
      // estimated before the parallel loop: it calls gmsh
      std::vector< unsigned int > poolSizes(_numOfFields);
      for(size_t i = 0; i < _numOfFields; ++i) {
        poolSizes[i] = common::dofPoolSize(domains(i), degree);
      }
#pragma omp parallel for
      for(size_t i = 0; i < _numOfFields; ++i) {
        new (&_fieldArray[i]) gmshfem::field::Field< T_Scalar, T_Form >(name + "_" + std::to_string(i), domains(i), type, degree, "", poolSizes[i], elementTypes);
      }

    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    ParrallelFieldManager< T_Scalar, T_Form >::ParrallelFieldManager(const std::vector< gmshfem::field::Field< T_Scalar, T_Form > > &fields) :
      _fieldArray(nullptr), _fields(fields), _numOfFields(fields.size()), _useVector(true)
    {
      if(_numOfFields == 0) {
        throw gmshfem::common::Exception("Trying to create a field manager with no fields");
      }
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    ParrallelFieldManager< T_Scalar, T_Form >::~ParrallelFieldManager()
    {
      // TODO : Fix this destructor to properly handle both cases
      // for(size_t i = 0; i < _numOfFields; ++i) {
      //   _fieldArray[i].~Field< T_Scalar, T_Form >();
      // }
      // delete[] _fieldArray;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Field< T_Scalar, T_Form >& ParrallelFieldManager< T_Scalar, T_Form >::operator[](const unsigned int i)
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
    const gmshfem::field::Field< T_Scalar, T_Form >& ParrallelFieldManager< T_Scalar, T_Form >::operator[](const unsigned int i) const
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
    size_t ParrallelFieldManager< T_Scalar, T_Form >::size() const
    {
      return _numOfFields;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::SubdomainField() :
      _name(), _fields()
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::SubdomainField(const std::string &name, const domain::Subdomain &domains, const gmshfem::field::FunctionSpaceOfForm< T_Form > &type, const unsigned int degree) :
      _name(name), _fields(domains.numberOfSubdomains(), name, domains, type, degree)
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::SubdomainField(const std::string &name, const std::vector< gmshfem::field::Field< T_Scalar, T_Form > > &fields) :
      _name(name), _fields(fields)
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::SubdomainField(const SubdomainField< T_Scalar, T_Form > &other) :
      _name(other._name), _fields(other._fields)
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::SubdomainField(SubdomainField< T_Scalar, T_Form > &&other) :
      _name(std::move(other._name)), _fields(std::move(other._fields))
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form > &SubdomainField< T_Scalar, T_Form >::operator=(const SubdomainField< T_Scalar, T_Form > &other)
    {
      _name = other._name;
      _fields = other._fields;
      return *this;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    SubdomainField< T_Scalar, T_Form >::~SubdomainField()
    {
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Form SubdomainField< T_Scalar, T_Form >::form() const
    {
      return T_Form;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    unsigned long long SubdomainField< T_Scalar, T_Form >::size() const
    {
      return _fields.size();
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    const gmshfem::field::Field< T_Scalar, T_Form > &SubdomainField< T_Scalar, T_Form >::operator()(const unsigned int i) const
    {
      if(i >= _fields.size()) {
        throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field '" + _name + "'");
      }

      return _fields[i];
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::field::Field< T_Scalar, T_Form > &SubdomainField< T_Scalar, T_Form >::operator()(const unsigned int i)
    {
      if(i >= _fields.size()) {
        throw gmshfem::common::Exception("Trying to access field(" + std::to_string(i) + ") of field '" + _name + "'");
      }

      return _fields[i];
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::domain::Domain SubdomainField< T_Scalar, T_Form >::getLocalDomain() const
    {

      gmshfem::domain::Domain domainTotal;
      for(unsigned i = 0; i < _fields.size(); ++i) {
        if(gmshddm::mpi::isItMySubdomain(i)) {
          const auto &field = _fields[i];
          domainTotal |= field.domain();
        }
      }

      return domainTotal;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    gmshfem::function::PiecewiseFunction< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value > SubdomainField< T_Scalar, T_Form >::buildUnifiedField() const
    {

      decltype(buildUnifiedField()) piecewiseFunc;

      for(unsigned i = 0; i < _fields.size(); ++i) {
        if(gmshddm::mpi::isItMySubdomain(i)) {
          const auto &field = _fields[i];
          piecewiseFunc.addFunction(field, field.domain());
        }
      }

      return piecewiseFunc;
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    void SubdomainField< T_Scalar, T_Form >::save(gmshddm::domain::Subdomain subdomain, const std::string filename)
    {
      save(subdomain, filename, 1, nullptr);
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    void SubdomainField< T_Scalar, T_Form >::save(gmshddm::domain::Subdomain subdomain, const std::string filename, const unsigned nSteps, const std::function< void(unsigned) > &loadStep)
    {
      // Save per subdomain uses the SaveField function of gmshfem
      // Here we want to make one save per RANK (so per IsItMySubdomain)
      using Values = std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object, gmshfem::numa::allocator< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object > >;
      using Precision = gmshfem::scalar::Precision< T_Scalar >;

      // The mesh queries don't depend on the step: only evaluate is redone for each step
      struct Block {
        int elementType;
        std::pair< int, int > entity;
        std::vector< Precision, gmshfem::numa::allocator< Precision > > coord;
        std::vector< Precision > nodesCoord;
      };

      int tag = gmsh::view::add("SubdomainField_" + std::to_string(gmshddm::mpi::getMPIRank()));

      std::string _format = "msh";

      std::vector< unsigned > myFields;
      for(unsigned int i = 0; i < _fields.size(); ++i) {
        if(gmshddm::mpi::isItMySubdomain(i))
          myFields.push_back(i);
      }

      std::vector< std::vector< Block > > blocks(myFields.size());
      std::vector< std::vector< std::size_t > > nodesTagsPerField(myFields.size());

#pragma omp parallel for
      for(unsigned int increm = 0; increm < myFields.size(); ++increm) {
        auto _domain = subdomain(myFields[increm]);
        for(auto itEntity = _domain.cbegin(); itEntity != _domain.cend(); ++itEntity) {
          std::vector< int > elementTypes;
          gmsh::model::mesh::getElementTypes(elementTypes, itEntity->first, itEntity->second);

          for(auto typeIndex = 0ULL; typeIndex < elementTypes.size(); ++typeIndex) {
            std::vector< std::size_t > gmshElementsTags;
            std::vector< double > gmshNodesCoord;
            std::string name;
            int dim;
            int degree;
            int gmshNbrNodesByElements;
            int numPrimaryNodes;
            gmsh::model::mesh::getElementProperties(elementTypes[typeIndex], name, dim, degree, gmshNbrNodesByElements, gmshNodesCoord, numPrimaryNodes);
            unsigned int nbrNodesByElements = gmshNbrNodesByElements;
            Block block{elementTypes[typeIndex], *itEntity, {}, std::vector< Precision >(nbrNodesByElements * 3, 0.)};
            for(auto i = 0U; i < nbrNodesByElements; ++i) {
              for(auto j = 0; j < dim; ++j) {
                block.nodesCoord[3 * i + j] = gmshNodesCoord[i * dim + j];
              }
            }

            std::vector< std::size_t > gmshNodesTags;
            std::vector< double > gmshNodesParametricCoord;
            gmsh::model::mesh::getNodesByElementType(elementTypes[typeIndex], gmshNodesTags, gmshNodesCoord, gmshNodesParametricCoord, itEntity->second, false);
            gmshfem::numa::copy(block.coord, gmshNodesCoord);

            gmsh::model::mesh::preallocateElementsByType(elementTypes[typeIndex], true, false, gmshElementsTags, gmshNodesTags, itEntity->second);
            gmsh::model::mesh::getElementsByType(elementTypes[typeIndex], gmshElementsTags, gmshNodesTags, itEntity->second);
            nodesTagsPerField[increm].insert(nodesTagsPerField[increm].end(), gmshNodesTags.begin(), gmshNodesTags.end());
            blocks[increm].push_back(std::move(block));
          }
        }
      }

      std::vector< std::size_t > gmshNodesTags;
      for(const auto &tags : nodesTagsPerField)
        gmshNodesTags.insert(gmshNodesTags.end(), tags.begin(), tags.end());
      nodesTagsPerField.clear();

      // NodeData needs one value per node: keep the first occurrence (nodes shared by elements or subdomains)
      std::vector< std::size_t > uniqueNodesTags;
      std::vector< std::size_t > valueIndex;
      std::vector< char > seen(gmshNodesTags.empty() ? 0 : *std::max_element(gmshNodesTags.begin(), gmshNodesTags.end()) + 1, 0);
      for(auto k = 0ULL; k < gmshNodesTags.size(); ++k) {
        if(!seen[gmshNodesTags[k]]) {
          seen[gmshNodesTags[k]] = 1;
          uniqueNodesTags.push_back(gmshNodesTags[k]);
          valueIndex.push_back(k);
        }
      }

      std::vector< Values > valuesPerField(myFields.size());
      Values values;
      std::vector< std::vector< double > > gmshData;
      for(unsigned step = 0; step < nSteps; ++step) {
        if(loadStep)
          loadStep(step);

#pragma omp parallel for
        for(unsigned int increm = 0; increm < myFields.size(); ++increm) {
          auto &_function = _fields[myFields[increm]].getEvaluableFunction();
          valuesPerField[increm].clear();
          for(const auto &block : blocks[increm]) {
            // evaluate only grows its output, never shrinks it: a reused vector would keep stale values
            Values blockValues;
// gmshfem collectif (barrier, single) : une equipe de 1 isole ce sous-domaine de la boucle externe
#ifdef HAVE_OPENMP
#pragma omp parallel num_threads(1)
#endif
            _function.evaluate(blockValues, block.coord, block.nodesCoord, block.elementType, block.entity);
            valuesPerField[increm].insert(valuesPerField[increm].end(), blockValues.begin(), blockValues.begin() + block.coord.size() / 3);
          }
        }

        values.clear();
        for(const auto &fieldValues : valuesPerField)
          values.insert(values.end(), fieldValues.begin(), fieldValues.end());

        // s_addNodeData appends to gmshData
        gmshData.assign(uniqueNodesTags.size(), {});
        gmshfem::post::s_addNodeData< T_Scalar >(tag, step, step, 0, valueIndex, uniqueNodesTags, gmshData, values);
      }

      if(_format.size()) {
        gmsh::view::write(tag, "" + filename + "." + _format);
      }
      gmsh::view::remove(tag);
    }

    template< class T_Scalar, gmshfem::field::Form T_Form >
    void SubdomainField< T_Scalar, T_Form >::saveElementsNode(gmshddm::domain::Subdomain subdomain, const std::string filename)
    {
      // Save per subdomain uses the SaveField function of gmshfem
      // Here we want to make one save per RANK (so per IsItMySubdomain)
      
      // Create tag per Rank with the name of the rank ig ?
      int tag = gmsh::view::add("SubdomainField_" + std::to_string(gmshddm::mpi::getMPIRank()));

      std::string _format = "msh";

      std::vector< unsigned > myFields;

      std::unordered_map< unsigned, std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object, gmshfem::numa::allocator< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object > >> valuesMap;
      std::unordered_map< unsigned, std::vector< std::size_t > > gmshElementsTagsMap;

      for (unsigned int i = 0; i < _fields.size(); ++i) {
        if(gmshddm::mpi::isItMySubdomain(i)) {
          myFields.push_back(i);
          valuesMap[i] = std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object, gmshfem::numa::allocator< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object > >();
          gmshElementsTagsMap[i] = std::vector< std::size_t >();
        }
      }

      unsigned int nbrNodesByElements = 0;

#pragma omp parallel for
      for (unsigned int increm = 0; increm < myFields.size(); ++increm) {
        unsigned int i = myFields[increm];
        auto &_function = _fields[i].getEvaluableFunction();
        auto _domain = subdomain(i);
        for(auto itEntity = _domain.cbegin(); itEntity != _domain.cend(); ++itEntity) {
          std::vector< int > elementTypes;
          gmsh::model::mesh::getElementTypes(elementTypes, itEntity->first, itEntity->second);
    
          for(auto typeIndex = 0ULL; typeIndex < elementTypes.size(); ++typeIndex) {
            std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object, gmshfem::numa::allocator< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object > > values;
            std::vector< std::size_t > gmshElementsTags;
            std::vector< double > gmshNodesCoord;
            std::string name;
            int dim;
            int degree;
            int gmshNbrNodesByElements;
            int numPrimaryNodes;
            gmsh::model::mesh::getElementProperties(elementTypes[typeIndex], name, dim, degree, gmshNbrNodesByElements, gmshNodesCoord, numPrimaryNodes);
            nbrNodesByElements = gmshNbrNodesByElements; // cursed
            std::vector< gmshfem::scalar::Precision< T_Scalar > > nodesCoord(nbrNodesByElements * 3, 0.);
            for(auto i = 0U; i < nbrNodesByElements; ++i) {
              for(auto j = 0; j < dim; ++j) {
                nodesCoord[3 * i + j] = gmshNodesCoord[i * dim + j];
              }
            }
    
            std::vector< std::size_t > gmshNodesTags;
            std::vector< double > gmshNodesParametricCoord;
            std::vector< gmshfem::scalar::Precision< T_Scalar >, gmshfem::numa::allocator< gmshfem::scalar::Precision< T_Scalar > > > coord;
            
            gmsh::model::mesh::getNodesByElementType(elementTypes[typeIndex], gmshNodesTags, gmshNodesCoord, gmshNodesParametricCoord, itEntity->second, false);
            gmshfem::numa::copy(coord, gmshNodesCoord);
    
            gmsh::model::mesh::preallocateElementsByType(elementTypes[typeIndex], true, false, gmshElementsTags, gmshNodesTags, itEntity->second);
  
            gmsh::model::mesh::getElementsByType(elementTypes[typeIndex], gmshElementsTags, gmshNodesTags, itEntity->second);
// gmshfem collectif (barrier, single) : une equipe de 1 isole ce sous-domaine de la boucle externe
#ifdef HAVE_OPENMP
#pragma omp parallel num_threads(1)
#endif
            _function.evaluate(values, coord, nodesCoord, elementTypes[typeIndex], *itEntity);
            valuesMap[i].insert(valuesMap[i].end(), values.begin(), values.end());
            gmshElementsTagsMap[i].insert(gmshElementsTagsMap[i].end(), gmshElementsTags.begin(), gmshElementsTags.end());
          }
        }
      }
#pragma omp barrier

      std::vector< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object, gmshfem::numa::allocator< typename gmshfem::MathObject< T_Scalar, gmshfem::field::DegreeOfForm< T_Form >::value >::Object > > values;
      std::vector< std::vector< double > > gmshData;
      std::vector< std::size_t > gmshElementsTags;

      for (unsigned int increm = 0; increm < myFields.size(); ++increm) {
        unsigned int i = myFields[increm];
        values.insert(values.end(), valuesMap[i].begin(), valuesMap[i].end());
        gmshElementsTags.insert(gmshElementsTags.end(), gmshElementsTagsMap[i].begin(), gmshElementsTagsMap[i].end());
      }
      gmshData.resize(gmshElementsTags.size());
      //addModelData
      gmshfem::post::s_addModelData< T_Scalar >(tag, 0, 0, 0, nbrNodesByElements, gmshElementsTags, gmshData, values);

      if(_format.size()) {
        gmsh::view::write(tag, "" + filename + "." + _format);
      }
    }


    template class SubdomainField< std::complex< double >, gmshfem::field::Form::Form0 >;
    template class SubdomainField< std::complex< double >, gmshfem::field::Form::Form1 >;
    template class SubdomainField< std::complex< double >, gmshfem::field::Form::Form2 >;
    template class SubdomainField< std::complex< double >, gmshfem::field::Form::Form3 >;

    // template class SubdomainField< double, gmshfem::field::Form::Form0 >;
    // template class SubdomainField< double, gmshfem::field::Form::Form1 >;
    // template class SubdomainField< double, gmshfem::field::Form::Form2 >;
    // template class SubdomainField< double, gmshfem::field::Form::Form3 >;


    template class SubdomainField< std::complex< float >, gmshfem::field::Form::Form0 >;
    template class SubdomainField< std::complex< float >, gmshfem::field::Form::Form1 >;
    template class SubdomainField< std::complex< float >, gmshfem::field::Form::Form2 >;
    template class SubdomainField< std::complex< float >, gmshfem::field::Form::Form3 >;

    // template class SubdomainField< float, gmshfem::field::Form::Form0 >;
    // template class SubdomainField< float, gmshfem::field::Form::Form1 >;
    // template class SubdomainField< float, gmshfem::field::Form::Form2 >;
    // template class SubdomainField< float, gmshfem::field::Form::Form3 >;


  } // namespace field


} // namespace gmshddm
