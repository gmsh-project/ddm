// GmshDDM - Copyright (C) 2019-2022, A. Royer, C. Geuzaine, Université de Liège
//
// See the LICENSE.txt file for license information. Please report all
// issues on https://gitlab.onelab.info/gmsh/ddm/issues

#include "Options.h"

#include <gmsh.h>
#include <gmshfem/GeometricObject.h>
#include <gmshfem/gmshfemDefines.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace gmshddm
{


  namespace common
  {


    // protected
    Options::Options()
    {
      _setDefault();
    }

    // protected
    Options::~Options()
    {
    }

    // protected
    void Options::_setDefault()
    {
      memory = false;
      processAffinity = problem::ProcessAffinity::GROUPED;
      nDom = 0;
      dofPoolSize = 0;
    }

    Options *Options::_instance = nullptr;

    Options *Options::instance()
    {
      if(_instance == nullptr) _instance = new Options();

      return _instance;
    }

    void Options::destroy()
    {
      if(_instance != nullptr) {
        delete _instance;
        _instance = nullptr;
      }
    }


    namespace
    {
      // Mesh vertices per element of a large mesh (a vertex is shared by ~6 tetrahedra, ~2 triangles, ...)
      double s_verticesPerElement(const int elementType)
      {
        // cached: getElementProperties costs more than the rest of the estimate
        static std::mutex mutex;
        static std::unordered_map< int, double > cache;
        std::lock_guard< std::mutex > lock(mutex);
        const auto it = cache.find(elementType);
        if(it != cache.end()) return it->second;

        std::string name;
        int dim, order, numNodes, numPrimaryNodes;
        std::vector< double > localNodeCoord;
        gmsh::model::mesh::getElementProperties(elementType, name, dim, order, numNodes, localNodeCoord, numPrimaryNodes);
        double ratio = 1.;
        if(dim == 3) {
          switch(numPrimaryNodes) {
          case 4: ratio = 1. / 6.; break; // tetrahedron
          case 5: ratio = 1. / 3.; break; // pyramid
          case 6: ratio = 1. / 2.; break; // prism
          default: break; // hexahedron
          }
        }
        else if(dim == 2 && numPrimaryNodes == 3) {
          ratio = 1. / 2.;
        }
        cache.emplace(elementType, ratio);
        return ratio;
      }
    } // namespace

    unsigned int dofPoolSize(const gmshfem::domain::GeometricObject &domain, const unsigned int degree)
    {
      if(Options::instance()->dofPoolSize != 0) {
        return Options::instance()->dofPoolSize;
      }
      // Every field reserves at least one pool, and DDM can have thousands of small fields: aim at one pool per field.
      // H1 count on the top-dimensional elements: p^dim per interior vertex, plus a boundary term in
      // p^(dim-1) n^((dim-1)/dim) (small subdomains have relatively more boundary), b fitted on 3dCube.
      const int dim = domain.maxDim();
      double vertices = 0., elements = 0.;
      for(auto it = domain.cbegin(); it != domain.cend(); ++it) {
        if(it->first != dim) continue;
        std::vector< int > elementTypes;
        gmsh::model::mesh::getElementTypes(elementTypes, it->first, it->second);
        for(const int elementType : elementTypes) {
          std::vector< std::size_t > elementTags, nodeTags;
          gmsh::model::mesh::preallocateElementsByType(elementType, true, false, elementTags, nodeTags, it->second);
          vertices += elementTags.size() * s_verticesPerElement(elementType);
          elements += elementTags.size();
        }
      }
      const double p = std::max(degree, 1u);
      double dofs = elements;
      if(dim > 0) {
        const double b = 1.15;
        dofs = vertices * std::pow(p, dim) + b * std::pow(p, dim - 1) * std::pow(elements, (dim - 1.) / dim);
      }
      return static_cast< unsigned int >(std::clamp(std::ceil(dofs), 16., static_cast< double >(GMSHFEM_DOF_MEMORY_POOL_SIZE)));
    }


  } // namespace common


} // namespace gmshddm
