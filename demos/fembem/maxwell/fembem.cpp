#include <pybind11/complex.h>
#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include "AnalyticalFunction.h"
#include "Function.h"
#include "gmsh.h"
#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshfem/Message.h>

using namespace gmshfem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::analytics;
using namespace gmshfem::post;
using namespace gmshfem::equation;

using namespace gmshfem::common;
using namespace gmshfem::system;

class BemppMesh {

private:
  int _tagSurface;
  int _dim;
  std::unordered_map<unsigned int, unsigned int>
      _nodeConnectBemppMeshToGmshMesh;
  std::vector<unsigned int> _elementsNode0;
  std::vector<unsigned int> _elementsNode1;
  std::vector<unsigned int> _elementsNode2;
  std::vector<double> _nodesCoordX;
  std::vector<double> _nodesCoordY;
  std::vector<double> _nodesCoordZ;

  unsigned int _renameNode(unsigned int nodeNum,
                           std::unordered_map<unsigned int, unsigned int>
                               &nodeConnectGmshMeshToBemppMesh) {
    auto it = nodeConnectGmshMeshToBemppMesh.find(nodeNum);
    if (it != nodeConnectGmshMeshToBemppMesh.end()) {
      return it->second;
    } else {
      unsigned int size = nodeConnectGmshMeshToBemppMesh.size();
      nodeConnectGmshMeshToBemppMesh.insert(
          std::pair<unsigned int, unsigned int>(nodeNum, size));
      _nodeConnectBemppMeshToGmshMesh.insert(
          std::pair<unsigned int, unsigned int>(size, nodeNum));
      return size;
    }
  }

  void _createSurfaceMesh() {
    gmshfem::common::Timer time;
    time.tick();
    std::vector<int> vEntities;
    gmsh::model::getEntitiesForPhysicalGroup(_dim, _tagSurface, vEntities);
    std::unordered_map<unsigned int, unsigned int>
        nodeConnectGmshMeshToBemppMesh;
    for (unsigned int ent = 0; ent < vEntities.size(); ent++) {
      std::vector<int> elementTypes;
      std::vector<std::vector<std::size_t>> elementTags;
      std::vector<std::vector<std::size_t>> nodeTags;
      gmsh::model::mesh::getElements(elementTypes, elementTags, nodeTags, _dim,
                                     vEntities[ent]);
      std::vector<std::size_t> nodeElem = nodeTags[0];
      int numElem = elementTags[0].size();
      _elementsNode0.resize(_elementsNode0.size() + numElem);
      _elementsNode1.resize(_elementsNode1.size() + numElem);
      _elementsNode2.resize(_elementsNode2.size() + numElem);
      unsigned int numNode0;
      unsigned int numNode1;
      unsigned int numNode2;

      for (int i = 0; i < numElem; i++) {
        numNode0 = _renameNode(nodeElem[3 * i], nodeConnectGmshMeshToBemppMesh);
        numNode1 =
            _renameNode(nodeElem[3 * i + 1], nodeConnectGmshMeshToBemppMesh);
        numNode2 =
            _renameNode(nodeElem[3 * i + 2], nodeConnectGmshMeshToBemppMesh);
        _elementsNode0[i] = numNode0;
        _elementsNode1[i] = numNode1;
        _elementsNode2[i] = numNode2;
      }
    }
    _nodesCoordX.resize(nodeConnectGmshMeshToBemppMesh.size());
    _nodesCoordY.resize(nodeConnectGmshMeshToBemppMesh.size());
    _nodesCoordZ.resize(nodeConnectGmshMeshToBemppMesh.size());
    for (unsigned int i = 0; i < nodeConnectGmshMeshToBemppMesh.size(); i++) {
      std::vector<double> coord;
      std::vector<double> parametricCoord;
      gmsh::model::mesh::getNode(_nodeConnectBemppMeshToGmshMesh[i], coord,
                                 parametricCoord);
      _nodesCoordX[i] = coord[0];
      _nodesCoordY[i] = coord[1];
      _nodesCoordZ[i] = coord[2];
    }
    time.tock();
    msg::info << "bem mesh created in " << time << msg::endl;
  }

public:
  BemppMesh(const int &tagSurface) : _tagSurface(tagSurface), _dim(2) {
    _createSurfaceMesh();
  }
  ~BemppMesh() {}

  const std::vector<unsigned int> &getElementsNode0() const {
    return _elementsNode0;
  }
  const std::vector<unsigned int> &getElementsNode1() const {
    return _elementsNode1;
  }
  const std::vector<unsigned int> &getElementsNode2() const {
    return _elementsNode2;
  }
  const std::vector<double> &getnodesCoordX() const { return _nodesCoordX; }
  const std::vector<double> &getnodesCoordY() const { return _nodesCoordY; }
  const std::vector<double> &getnodesCoordZ() const { return _nodesCoordZ; }
  void GmshGlobalEdgeNumFollowingBemDofOrder(std::vector<int> &GmshGlobalEdgeNumFollowingBemDofOrder,const std::vector< int> &edgeNodes){
    std::vector<int> edgeNodesInGmshMesh(edgeNodes.size());
    for(unsigned int i=0;i<edgeNodes.size();i++){
      edgeNodesInGmshMesh[i]=  _nodeConnectBemppMeshToGmshMesh[edgeNodes[i]];
    }
    gmsh::model::mesh::getEdgeNumber(edgeNodesInGmshMesh,GmshGlobalEdgeNumFollowingBemDofOrder);
  }

  static void
  generateKeysFromNumEdges(const std::vector<int> &numEdges,
                           std::vector<std::pair<int, int>> &keys) {
    keys.resize(numEdges.size());
    for (unsigned int i = 0; i < numEdges.size(); i++) {
      keys[i] = std::pair<int, int>(1, numEdges[i]);
    }
  }
};

#pragma GCC visibility push(hidden)
class BemFormulation
    : public gmshfem::problem::Formulation<std::complex<double>> {
private:
  std::string _name;
  pybind11::module _bem;
  gmshfem::field::FieldInterface<std::complex<double>> *_E;
  BemppMesh _surfaceMesh;
  std::vector<std::pair<int, int>> _keysFollowingBemDofOrder;
  std::complex<double> _Zm;
  std::complex<double> _Zp;
  double _ke;
  gmshfem::field::FieldInterface<std::complex<double>> *_interfaceFieldG;
  bool _physicalSourceForIE;
  bool _artificialSourceForIE;
  std::vector<double> _ChangeOfBasisVectorBemToGmsh;

public:
  BemFormulation(const std::string &name,
                 gmshfem::field::FieldInterface<std::complex<double>> *E,
                 const BemppMesh &surfaceMesh, const std::complex<double> &Zm,
                 const std::complex<double> &Zp,
                 const double &ke,
                 gmshfem::field::FieldInterface<std::complex<double>> *g)
      : gmshfem::problem::Formulation<std::complex<double>>(name), _E(E),
        _surfaceMesh(surfaceMesh), _Zm(Zm),_Zp(Zp), _ke(ke), _interfaceFieldG(g),
        _physicalSourceForIE(false), _artificialSourceForIE(false),_ChangeOfBasisVectorBemToGmsh() {
    // load our bem.py module
    _bem = pybind11::module::import("bem");
  }
  void initSystem(const std::string &matrixOptions = "") {}
  void removeTerms() { msg::info << "bem remove terms" << msg::endl; }
  void removeSystem() { msg::info << "bem remove system" << msg::endl; }
  void setSystemToZero() { msg::info << "bem set system to zero" << msg::endl; }
  void setRHSToZero() { msg::info << "bem set rhs to zero" << msg::endl; }
  void setPhysicalSource(bool physicalCommutator) {
    this->_physicalSourceForIE = physicalCommutator;
  }
  void setArtificialSource(bool artificialCommutator) {
    this->_artificialSourceForIE = artificialCommutator;
  }

  gmshfem::common::Timer
  pre(const gmshfem::problem::DofsSort::Algorithm algo =
          gmshfem::common::Options::instance()->dofsSortAlgorithm) {
    msg::info << "Bem pre-process " << _name << "..." << msg::endl;
    gmshfem::common::Timer time;
    time.tick();
    std::vector<int> localMultiplersGMSH;
    int elementType=2;//triangle
    gmsh::model::mesh::getLocalMultipliersForHcurl0(elementType,localMultiplersGMSH);
    _bem.attr("pre")(
        _ke, _surfaceMesh.getElementsNode0(), _surfaceMesh.getElementsNode1(),
        _surfaceMesh.getElementsNode2(), _surfaceMesh.getnodesCoordX(),
        _surfaceMesh.getnodesCoordY(), _surfaceMesh.getnodesCoordZ(), _Zm,_Zp,localMultiplersGMSH);

    pybind11::object edgeNodesFollowingBemDofOrderPython = _bem.attr("getEdgeNodesInBemDofOrder")();
    std::vector<int> edgeNodes =pybind11::cast<std::vector<int>>(edgeNodesFollowingBemDofOrderPython);
    pybind11::object ChangeOfBasisVectorPython = _bem.attr("getChangeOfBasisVector")();
    _ChangeOfBasisVectorBemToGmsh =  pybind11::cast<std::vector<double>>(ChangeOfBasisVectorPython);
    _bem.attr("clearGlobalVariable")();
    std::vector<int> GmshGlobalEdgeNumFollowingBemDofOrder;
    _surfaceMesh.GmshGlobalEdgeNumFollowingBemDofOrder(GmshGlobalEdgeNumFollowingBemDofOrder,edgeNodes);
    BemppMesh::generateKeysFromNumEdges(GmshGlobalEdgeNumFollowingBemDofOrder, _keysFollowingBemDofOrder);
    for (unsigned int i = 0; i < _keysFollowingBemDofOrder.size(); ++i) {
      dofs::UnknownDof<scalar::Precision<std::complex<double>>> *dof =
          new dofs::UnknownDof<scalar::Precision<std::complex<double>>>(
              _keysFollowingBemDofOrder[i].first + GMSHFEM_DOF_FIELD_OFFSET * _E->tag(),
              _keysFollowingBemDofOrder[i].second);
      dof->numDof(i + 1);
      _E->setDof(dof);
    }
    time.tock();
    msg::info << _keysFollowingBemDofOrder.size()
              << " unknown dofs created in " << time << "s:" << msg::endl;
    return time;
  }
  gmshfem::common::Timer
  assemble(const gmshfem::problem::ElementsSort::Algorithm algo =
               gmshfem::common::Options::instance()->elementsSortAlgorithm) {
    msg::info << "bem assemble" << msg::endl;
    return gmshfem::common::Timer();
  }

  gmshfem::common::Timer solve(const bool reusePreconditioner = false) {
    msg::info << "bem solve" << msg::endl;
    gmshfem::common::Timer time;
    time.tick();
    unsigned int nDof =_keysFollowingBemDofOrder.size();
    std::vector<std::complex<double>> g_gmshfem(nDof);
    std::vector<std::complex<double>> g_bem;
    g_bem.resize(nDof);
    _interfaceFieldG->getValues(_keysFollowingBemDofOrder, g_gmshfem, 0, _keysFollowingBemDofOrder.size());
    //low order basis Hdiv in gmshfem (ei low order hcurl basis): n^ei
    //low order basis Hdiv in bempp (ei low order hcurl basis): ei^n
    double coef=1.;
    msg::info<<"gp_fem :"<<msg::endl;
    for (unsigned int i = 0; i < nDof; i++) {
      msg::info<<g_gmshfem[i]<<msg::endl;
      g_bem[i] =coef* g_gmshfem[i]*_ChangeOfBasisVectorBemToGmsh[i];
    }
    pybind11::object EbemPython = _bem.attr("solveIE")(
        g_bem,_physicalSourceForIE, _artificialSourceForIE,_Zm);
    std::vector<std::complex<double>> E_bem =
        pybind11::cast<std::vector<std::complex<double>>>(EbemPython);
    std::vector<std::complex<double>> E_gmshfem(nDof);
    msg::info<<"Ep_gmsh :"<<msg::endl;
    //coef=1;
    for (unsigned int i = 0; i < nDof; i++) {
      E_gmshfem[i] = coef*E_bem[i]/_ChangeOfBasisVectorBemToGmsh[i];
      msg::info<<E_gmshfem[i]<<msg::endl;
    }
    _E->assignValues(E_gmshfem);
    time.tock();
    msg::info << "bem solve in " << time << "s"<< msg::endl;
    return time;
  }

  void SCS_Plot(const int &nbrOfterm,const double &kint,const int &R,const int &rho,const int &number_of_angle) {
    /*msg::info << "SCS..." << msg::endl;
    gmshfem::common::Timer time;
    time.tick();
    unsigned int nDofInBoundaryP1 = _mappingBemDofToGmshDofFieldg.size();
    std::vector<std::complex<double>> g_gmshfem(nDofInBoundaryP1);
    std::vector<std::complex<double>> g_bem(nDofInBoundaryP1);
    _interfaceFieldG->getValues(_keys, g_gmshfem, 0, _keys.size());
    for (unsigned int i = 0; i < nDofInBoundaryP1; i++) {
      g_bem[i] = g_gmshfem[_mappingBemDofToGmshDofFieldg[i].first];
    }
    unsigned int nDofu = _u->nbrDofs();
    std::vector<std::complex<double>> u_gmshfem(nDofu);
    std::vector<std::complex<double>> u_bem(nDofInBoundaryP1);
    _u->getValues(_keys, u_gmshfem, 0, _keys.size());
    for (unsigned int i = 0; i < nDofInBoundaryP1; i++) {
      u_bem[i] = u_gmshfem[_mappingBemDofToGmshDofFieldg[i].first];
    }

    _bem.attr("plot_farField")(
        nbrOfterm,kint,_kout,R,rho,number_of_angle,u_bem,g_bem,_Tp);
    time.tock();
    msg::info << "in " << time << "s"<< msg::endl;*/
  }


};
#pragma GCC visibility pop



int main(int argc, char **argv) {

  gmshddm::common::GmshDdm gmshDdm(argc, argv);
  /****
   *  start python interpreter
   ****/
  pybind11::scoped_interpreter guard{};

  /****
   * Data input
   ****/
  double pi = 3.14159265359;
  double epsrext=1;
  double murext=1;
  double epsrint=1;
  double murint=1;
  double mu0=4*pi*1e-7;
  double eps0=8.854187817e-12;
  double muext=murext*mu0;
  double epsext=eps0*epsrext;
  double muint=murint*mu0;
  double epsint=eps0*epsrint;
  double frequency=3./(2.*pi*std::sqrt(epsint*muint));
  double w=2*pi*frequency;
  std::complex<double> im(0., 1.);
  std::complex<double> k1e=im*w*epsext;
  std::complex<double> k2e=im * w*muext;
  double ke=std::sqrt(real(-k1e*k2e));
  std::complex<double> k1i=im*w*epsint;
  std::complex<double> k2i=im * w*muint;
  double ki=std::sqrt(real(-k1i*k2i));
  double Zm=std::sqrt(muint/epsint);
  double Zp=std::sqrt(muext/epsext);
  double tagSurface=11;
  double r = 1;
  std::string gauss = "Gauss8";
  int FEorder = 0;
  gmshDdm.userDefinedParameter(r, "r");
  gmshDdm.userDefinedParameter(gauss, "gauss");
  gmshDdm.userDefinedParameter(FEorder, "FEorder");
  double lc = 2 * pi / (5. * std::max(ki, ke));
  gmshDdm.userDefinedParameter(lc, "lc");
  /****
   * Gmsh part
   ****/
  gmsh::model::add("sphere");
  gmsh::model::occ::addPoint(0.5, 0, 0, 1);
  gmsh::model::occ::addSphere(0, 0, 0, r, 1);
  gmsh::model::occ::synchronize();
  gmsh::model::addPhysicalGroup(3, {1}, 1);
  gmsh::model::setPhysicalName(3, 1, "volume (sphere)");
  gmsh::model::addPhysicalGroup(2, {1}, tagSurface);
  gmsh::model::setPhysicalName(2, tagSurface, "surface");
  gmsh::option::setNumber("Mesh.CharacteristicLengthMin", lc);
  gmsh::option::setNumber("Mesh.CharacteristicLengthMax", lc);
  gmsh::model::mesh::generate(3);
  //gmsh::fltk::run();
  gmsh::write("mesh.msh");
  /****
   * create surface mesh
   ****/
  BemppMesh surfaceMesh(tagSurface);

  /****
   * ddm part
   ******/
  msg::info << "********************************" << msg::endl;
  msg::info << " Wave properties:" << msg::endl;
  msg::info << " - kint = " << ki << " [1/m]." << msg::endl;
  msg::info << " - kout = " << ke << " [1/m]." << msg::endl;
  msg::info << " Problem properties:" << msg::endl;
  msg::info << " - Zp : " <<Zp<< msg::endl;
  msg::info << " - Zm : " <<Zm<< msg::endl;
  msg::info << " - FEOrder = " << FEorder << "" << msg::endl;
  msg::info << " Mesh properties:" << msg::endl;
  unsigned int pointsByWl = (2 * pi / std::max(ki, ke)) / lc;
  msg::info << " - Approximate number of points by wavelength = " << pointsByWl
            << "" << msg::endl;

  msg::info << "********************************" << msg::endl;
   // create domain
  gmshddm::domain::Subdomain omega(2);
  gmshddm::domain::Interface sigma(2);
  omega(0) = gmshfem::domain::Domain(3, 1);
  omega(1) = gmshfem::domain::Domain(2, tagSurface);
  sigma(0, 1) = gmshfem::domain::Domain(2, tagSurface);
  sigma(1, 0) = gmshfem::domain::Domain(2, tagSurface);
  // Create fields
  gmshddm::field::SubdomainField<std::complex<double>,
                                 gmshfem::field::Form::Form1>
  E("E", omega | sigma,
    gmshfem::field::FunctionSpaceTypeForm1::HierarchicalHCurl, FEorder);
  gmshddm::field::InterfaceField<std::complex<double>,
                             gmshfem::field::Form::Form2>
  g("g", sigma, gmshfem::field::FunctionSpaceTypeForm2::P_HierarchicalHCurl,0);
  // Define subdomain formulations
  std::vector<gmshfem::problem::Formulation<std::complex<double>> *> vol(2);
  vol[0] = new gmshfem::problem::Formulation<std::complex<double>>("int");
  vol[1] = new BemFormulation("ext", &E(1), surfaceMesh, Zm,Zp, ke, &g(0, 1));
  // Define interface formulations
  std::vector<std::unordered_map<
      unsigned int, gmshfem::problem::Formulation<std::complex<double>> *>>
      sur(2);
  sur[0][1] =
      new gmshfem::problem::Formulation<std::complex<double>>("interface_01");
  sur[1][0] =
      new gmshfem::problem::Formulation<std::complex<double>>("interface_10");
  // Define ddm formulation
  gmshddm::problem::Formulation<std::complex<double>> formulation(
      "weak coupling", vol, sur);
VectorFunction< std::complex< double > > n = normal< std::complex< double > >();
  // Tell to the formulation that g is field that have to be exchanged between
  // subdomains
  formulation.addInterfaceField(g);
  formulation(0).galerkin( curl(dof(E(0))), curl(tf(E(0))), omega(0), gauss);
  formulation(0).galerkin(- ki *ki * dof(E(0)), tf(E(0)), omega(0), gauss);
  formulation(0).galerkin(im*ki*Zm*formulation.artificialSource(g(1, 0)), tf(E(0)),
                          sigma(0, 1), gauss); // base Hdiv: n^e
  /*formulation(0).galerkin(-im*ki*Zm/Zp* n % (dof(E(0)) % n) , tf(E(0)),
                          sigma(0, 1), gauss);*/
  formulation(0).galerkin(-im*ki*Zm/Zp* dof(E(0))  , tf(E(0)),
                          sigma(0, 1), gauss);

  // INTERFACE TERMS
  formulation(1, 0).galerkin(dof(g(1, 0)), tf(g(1, 0)), sigma(1, 0), gauss);
  formulation(1, 0).galerkin(-formulation.artificialSource(g(0, 1)),
                             tf(g(1, 0)), sigma(1, 0), gauss);

   Field<std::complex<double>, Form::Form2> * fieldProjected1=
   new Field<std::complex<double>, Form::Form2>(
       "v1", sigma(1, 0),
       gmshfem::field::FunctionSpaceTypeForm2::P_HierarchicalHCurl,0);

  formulation(1, 0).galerkin(dof(*fieldProjected1), tf(*fieldProjected1), sigma(1, 0), gauss);
  formulation(1, 0).galerkin(-E(1) , tf(*fieldProjected1), sigma(1, 0), gauss);// base Hdiv: n^e
  formulation(1, 0).galerkin(-(1./Zp+1./Zm)* dof(*fieldProjected1), tf(g(1, 0)), sigma(1, 0), gauss);

  formulation(0, 1).galerkin(dof(g(0, 1)), tf(g(0, 1)), sigma(0, 1), gauss);
  formulation(0, 1).galerkin(-formulation.artificialSource(g(1, 0)),
                             tf(g(0, 1)), sigma(0, 1), gauss);

   Field<std::complex<double>, Form::Form2> * fieldProjected0=
   new Field<std::complex<double>, Form::Form2>(
       "v0", sigma(0, 1),
       gmshfem::field::FunctionSpaceTypeForm2::P_HierarchicalHCurl,0);
  formulation(0, 1).galerkin(dof(*fieldProjected0), tf(*fieldProjected0), sigma(0, 1), gauss);
  formulation(0, 1).galerkin(-E(0) , tf(*fieldProjected0), sigma(0, 1), gauss);// base Hdiv: n^e
  formulation(0, 1).galerkin((1./Zp+1./Zm)*  dof(*fieldProjected0), tf(g(0, 1)), sigma(0, 1), gauss);
  // Solve the DDM formulation
  formulation.solve("gmres");

  /****
   * L2 relative error
   ******/

  AnalyticalFunction<
      maxwell3D::MMagneticSurfaceCurrent<std::complex<double>>>
      Mexact(ki, ke,k2i,k2e, r);
    msg::info << sqrt(integrate(pow(real(yComp(Mexact) - yComp(E(1) % n)), 2), omega(1), gauss)/integrate(pow(real(yComp(Mexact)), 2), omega(1), gauss))<<msg::endl;
  //  msg::info<<integrate(pow(abs(yComp(VectorFunction< std::complex< double > >(E(1)) % n)), 2), omega(1), gauss)<<msg::endl;
/*

  msg::info << integrate(abs(zComp(Mexact) ), omega(1), gauss) << msg::endl;
  msg::info << integrate(abs(zComp(VectorFunction< std::complex< double > >(E(1)) % n)), omega(1), gauss) << msg::endl;
/*
    integrate(pow(abs(xComp(Mexact) - xComp( VectorFunction< std::complex< double > >(E(1)) % n)), 2), omega(1), gauss)/integrate(pow(abs(xComp(Mexact)), 2), omega(1), gauss)*/
/*
  std::complex<double> e =
      integrate(pow(abs(yComp(Mexact) - yComp(VectorFunction< std::complex< double > >(E(1)) % n)), 2), omega(1), gauss)/integrate(pow(abs(yComp(Mexact)), 2), omega(1), gauss)+
      integrate(pow(abs(zComp(Mexact) - zComp(VectorFunction< std::complex< double > >(E(1)) % n)), 2), omega(1), gauss)/integrate(pow(abs(zComp(Mexact)), 2), omega(1), gauss);
  msg::info << "L_2 relative error = " << sqrt(e) << msg::endl;*/
  //Bistatic SCS
  /*BemFormulation *formulationCopy = dynamic_cast<BemFormulation*>(&formulation(1));
  formulationCopy->SCS_Plot(10,kint,r,rho,200);*/
  //gmshfem::post::save(E(0),omega(1),"M");
/*
  delete fieldProjected0;
  delete fieldProjected1;*/

  return 0;
}
