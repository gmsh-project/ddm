#ifndef PADE_BOUNDARIES_H
#define PADE_BOUNDARIES_H

#include <complex>
#include <string>
#include <cmath>
#include <gmshfem/ScalarFunction.h>
#include <gmshfem/Field.h>
#include <gmshfem/Domain.h>
#include <vector>
#include "Mesh.h"
#include "PadeUtils.h"

#define FieldT gmshfem::field::Field< std::complex< double >, gmshfem::field::Form::Form0 >

class Face
{
  private:
    std::unique_ptr<FieldT> _v;
    std::vector<std::unique_ptr<FieldT>> _uHABC;
    const example::Subdomain& _owningSubdomain;
    const example::DIR _dir;
    PadeCoefs _padeCoefs;

   public:
    Face() = delete;
    Face(const example::Subdomain& domain, const example::DIR dir, PadeCoefs config) : 
    _owningSubdomain(domain),
     _dir(dir),
    _padeCoefs(config)
    {
    }
    
    FieldT* getV() { return _v.get();}
    FieldT* getUHABC(unsigned i) { return _uHABC.at(i).get();}
    void writeFormulation(gmshfem::problem::Formulation< std::complex< double > > &formulation, FieldT& u, gmshfem::function::ScalarFunction<std::complex<double>> k);
};

class Edge {
  private:
   std::vector< std::array<std::unique_ptr< FieldT >, 2> > _v;
   std::vector< std::vector< std::unique_ptr< FieldT > > > _uHABC_E;
   std::array<Face*, 2> _faces;

   const example::Subdomain &_owningSubdomain;
   const std::array< example::DIR, 3 > _dir;
   PadeCoefs _padeCoefs;

  public:
    Edge() = delete;
    Edge(const example::Subdomain& domain, std::array<Face*, 2> _faces, const std::array<example::DIR, 3> dir, PadeCoefs config) : 
    _owningSubdomain(domain),
    _faces(_faces),
    _dir(dir),
    _padeCoefs(config)
    {
    }

    FieldT* getV(unsigned i, unsigned j) { return _v.at(i).at(j).get();}
    FieldT* getUHABC_E(unsigned i, unsigned j) { return _uHABC_E.at(i).at(j).get();}
    void writeFormulation(gmshfem::problem::Formulation< std::complex< double > > &formulation, gmshfem::function::ScalarFunction<std::complex<double>> k);
};

class Corner {
  private:
    std::vector< std::vector<std::array<std::unique_ptr< FieldT >, 3>>> _v;
    std::vector< std::vector< std::vector< std::unique_ptr< FieldT > > > > _uHABC_C;
    std::array< Edge *, 3 > _edges;

    const example::Subdomain &_owningSubdomain;
    const std::array< bool, 3 > _dir;
    PadeCoefs _padeCoefs;

  public:
    Corner() = delete;
    Corner(const example::Subdomain& domain, std::array<Edge*, 3> edges, const std::array<bool, 3> dir, PadeCoefs config) : 
    _owningSubdomain(domain),
    _edges(edges),
    _dir(dir),
    _padeCoefs(config)
    {
    }

    FieldT* getV(unsigned i, unsigned j, unsigned k) { return _v.at(i).at(j).at(k).get();}
    FieldT* getUHABC_C(unsigned i, unsigned j, unsigned k) { return _uHABC_C.at(i).at(j).at(k).get();}
    void writeFormulation(gmshfem::problem::Formulation< std::complex< double > > &formulation, gmshfem::function::ScalarFunction<std::complex<double>> k);
};


#undef FieldT // Don't pollute the namespace
#endif // PADE_BOUNDARIES_H