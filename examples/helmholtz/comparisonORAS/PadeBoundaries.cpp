#include "PadeBoundaries.h"
#include <gmshfem/Formulation.h>
#define FieldT gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 >

using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::equation;

#define gauss ("Gauss10")
static const double pi = 3.141592653589793238462643383279;
static const std::complex< double > im(0, 1);

void Face::writeFormulation(gmshfem::problem::Formulation< std::complex< double > > &formulation, FieldT& u, gmshfem::function::ScalarFunction<std::complex<double>> k)
{
  auto dom = _owningSubdomain.getFaces().at(_dir);

  // Define the LM field
  _v = std::make_unique< FieldT >("v",
                                  dom,
                                  gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1,
                                  _padeCoefs.fieldOrder);

  // Define the HABC fields
  for(unsigned i = 0; i < _padeCoefs.N; i++) {
    _uHABC.push_back(std::make_unique< FieldT >("uHABC" + std::to_string(i),
                                                dom,
                                                gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1,
                                                _padeCoefs.fieldOrder));
  }

  

  // Apply the LM on the boundary for the main field
  formulation.integral(dof(*_v), tf(u), dom, gauss);

  // 0-th order part of the LM
  formulation.integral( dof(*_v), tf(*_v), dom, gauss);
  formulation.integral( im * k * _padeCoefs.eitheta2 * dof(u), tf(*_v), dom, gauss);

  for(unsigned int m = 0; m < _padeCoefs.N; ++m) {
    auto &uH = *_uHABC[m];
    // Terms to add to the LM
    formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[m] * dof(u), tf(*_v), dom, gauss);
    formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[m] * dof(uH), tf(*_v), dom, gauss);

    // Auxiliary field equations. Boundary conditions are applied by Edges and artificial sources
    formulation.integral(grad(dof(uH)), grad(tf(uH)), dom, gauss);
    formulation.integral(-k * k * (_padeCoefs.eitheta * _padeCoefs.c[m] + 1.) * dof(uH), tf(uH), dom, gauss);
    formulation.integral(-k * k * _padeCoefs.eitheta * (_padeCoefs.c[m] + 1.) * dof(u), tf(uH), dom, gauss);


  }
}

void Edge::writeFormulation(gmshfem::problem::Formulation< std::complex< double > > &formulation, gmshfem::function::ScalarFunction< std::complex< double > > k)
{
  auto dom = _owningSubdomain.getEdges().at(_dir);

  // define the 2N LM field
  // We assume they are sorted in X Y Z fashion

  for (unsigned n = 0; n < _padeCoefs.N; n++) {
    _v.push_back({std::make_unique< FieldT >("v_edge_0" + std::to_string(n),
                                             dom,
                                             gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1,
                                             _padeCoefs.fieldOrder),
                  std::make_unique< FieldT >("v_edge_1" + std::to_string(n),
                                             dom,
                                             gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1,
                                             _padeCoefs.fieldOrder)});
  }

  // define the N² HABC fields
  for (unsigned n = 0; n < _padeCoefs.N; n++) {
    std::vector< std::unique_ptr< FieldT > > uHABC_n;
    for (unsigned m = 0; m < _padeCoefs.N; m++) {
      uHABC_n.push_back(std::make_unique< FieldT >("uHABC_edge_" + std::to_string(n) + "_" + std::to_string(m),
                                                  dom,
                                                  gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1,
                                                  _padeCoefs.fieldOrder));
    }
    _uHABC_E.push_back(std::move(uHABC_n));
  }

  // Applay the LM on the boundary of the face auxiliary field
  // And build that LM
  for(unsigned f = 0; f < 2; ++f) {
    for(unsigned n = 0; n < _padeCoefs.N; n++) {
      auto &uf = *_faces[f]->getUHABC(n);
      auto &v = *_v[n][f];

      formulation.integral(dof(v), tf(uf), dom, gauss);

      // Low order part of the LM
      formulation.integral(dof(v), tf(v), dom, gauss);
      formulation.integral(im * k * _padeCoefs.eitheta2 * dof(uf), tf(v), dom, gauss);

      // Add the combination of the auxiliary fields to the LM
      for (unsigned m = 0; m < _padeCoefs.N; m++) {
        auto &uH = *_uHABC_E[n][m];
        formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[m] * dof(uf), tf(v), dom, gauss);
        formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[m] * dof(uH), tf(v), dom, gauss);

        // Auxiliary field equations. Boundary conditions are applied by Edges and artificial sources
        if(f == 0) {
          formulation.integral(grad(dof(uH)), grad(tf(uH)), dom, gauss); // Only once
        }
        formulation.integral(-k * k * (_padeCoefs.eitheta * _padeCoefs.c[m] + 1.) * dof(uH), tf(uH), dom, gauss);
        formulation.integral(-k * k * _padeCoefs.eitheta * (_padeCoefs.c[m] + 1.) * dof(uf), tf(uH), dom, gauss);
      }
    }
  }
}

void Corner::writeFormulation(gmshfem::problem::Formulation< std::complex< double > > &formulation, gmshfem::function::ScalarFunction< std::complex< double > > k)
{
  auto dom = _owningSubdomain.getCorners().at(_dir);

  // Define the 3N² LM field
  for(unsigned n = 0; n < _padeCoefs.N; n++) {
    _v.resize(_padeCoefs.N);
    for(unsigned m = 0; m < _padeCoefs.N; m++) {
      _v[n].push_back({std::make_unique< FieldT >("v_corner_x_" + std::to_string(n) + "_" + std::to_string(m),
                                               dom,
                                               gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1,
                                               _padeCoefs.fieldOrder),
                    std::make_unique< FieldT >("v_corner_y_" + std::to_string(n) + "_" + std::to_string(m),
                                               dom,
                                               gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1,
                                               _padeCoefs.fieldOrder),
                    std::make_unique< FieldT >("v_corner_z_" + std::to_string(n) + "_" + std::to_string(m),
                                               dom,
                                               gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1,
                                               _padeCoefs.fieldOrder)});
    }
  }

  // Define the N³ HABC fields
  _uHABC_C.resize(_padeCoefs.N);
  for(unsigned n = 0; n < _padeCoefs.N; n++) {
    _uHABC_C[n].resize(_padeCoefs.N);
    for(unsigned m = 0; m < _padeCoefs.N; m++) {
      _uHABC_C[n][m].resize(_padeCoefs.N);
      std::vector< std::unique_ptr< FieldT > > uHABC_n;
      for(unsigned l = 0; l < _padeCoefs.N; l++) {
        _uHABC_C[n][m][l] = std::make_unique< FieldT >("uHABC_corner_" + std::to_string(n) + "_" + std::to_string(m) + "_" + std::to_string(l),
                                                       dom,
                                                       gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1,
                                                       _padeCoefs.fieldOrder);
      }
    }
  }

  
  // Note on ordering (Although auxiliary fields are inveriant up to index permutation ?)
  // Edges have field "  N O", "M O" and "M N  " and the missing inedx is for the corner field

  // First edge
  for (unsigned n = 0; n < _padeCoefs.N; ++n) {
    for (unsigned o = 0; o < _padeCoefs.N; ++o) {
      auto &ue = *_edges[0]->getUHABC_E(n, o);
      auto &v = *_v[n][o][0];

      // Apply the LM
      formulation.integral(dof(v), tf(ue), dom, gauss);

      // Low order part of the LM
      formulation.integral(dof(v), tf(v), dom, gauss);
      formulation.integral(im * k * _padeCoefs.eitheta2 * dof(ue), tf(v), dom, gauss);

      // Add the combination of the auxiliary fields to the LM
      for (unsigned m = 0; m < _padeCoefs.N; ++m) {
        auto &uH = *_uHABC_C[m][n][o];
        formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[m] * dof(ue), tf(v), dom, gauss);
        formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[m] * dof(uH), tf(v), dom, gauss);

      }
    }
  }
  
  // Second  edge
  for (unsigned m = 0; m < _padeCoefs.N; ++m) {
    for (unsigned o = 0; o < _padeCoefs.N; ++o) {
      auto &ue = *_edges[1]->getUHABC_E(m, o);
      auto &v = *_v[m][o][1];

      // Apply the LM
      formulation.integral(dof(v), tf(ue), dom, gauss);

      // Low order part of the LM
      formulation.integral(dof(v), tf(v), dom, gauss);
      formulation.integral(im * k * _padeCoefs.eitheta2 * dof(ue), tf(v), dom, gauss);

      // Add the combination of the auxiliary fields to the LM
      for (unsigned n = 0; n < _padeCoefs.N; ++n) {
        auto &uH = *_uHABC_C[m][n][o];
        formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[n] * dof(ue), tf(v), dom, gauss);
        formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[n] * dof(uH), tf(v), dom, gauss);

      }
    }
  }

  // Third  edge
  for (unsigned m = 0; m < _padeCoefs.N; ++m) {
    for (unsigned n = 0; n < _padeCoefs.N; ++n) {
      auto &ue = *_edges[2]->getUHABC_E(m, n);
      auto &v = *_v[m][n][2];

      // Apply the LM
      formulation.integral(dof(v), tf(ue), dom, gauss);

      // Low order part of the LM
      formulation.integral(dof(v), tf(v), dom, gauss);
      formulation.integral(im * k * _padeCoefs.eitheta2 * dof(ue), tf(v), dom, gauss);

      // Add the combination of the auxiliary fields to the LM
      for (unsigned o = 0; o < _padeCoefs.N; ++o) {
        auto &uH = *_uHABC_C[m][n][o];
        formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[o] * dof(ue), tf(v), dom, gauss);
        formulation.integral(im * k * _padeCoefs.eitheta2 * 2. / _padeCoefs.M * _padeCoefs.c[o] * dof(uH), tf(v), dom, gauss);

      }
    }
  }

  // Auxiliary field equation (weighted average)
  for(unsigned m = 0; m < _padeCoefs.N; ++m) {
    for(unsigned n = 0; n < _padeCoefs.N; ++n) {
      for(unsigned o = 0; o < _padeCoefs.N; ++o) {
        auto &uH = *_uHABC_C[m][n][o];
        formulation.integral(_padeCoefs.eitheta * (_padeCoefs.c[m] + _padeCoefs.c[n] + _padeCoefs.c[o]) * dof(uH), tf(uH), dom, gauss);
        formulation.integral(_padeCoefs.eitheta * (_padeCoefs.c[m] + 1.0) * dof(*_edges[0]->getUHABC_E(n,o)), tf(uH), dom, gauss);
      }
    }
  }
}
