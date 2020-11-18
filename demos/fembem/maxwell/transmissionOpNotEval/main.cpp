#include "AnalyticalFunction.h"
#include "gmsh.h"
#include <gmshddm/BemFormulation.h>
#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshfem/Message.h>
#include <pybind11/complex.h>
#include <pybind11/embed.h>
#include <pybind11/stl.h>
using namespace gmshfem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::analytics;
using namespace gmshfem::post;
using namespace gmshfem::equation;

//***************************************
// BemMesh
//***************************************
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
  std::vector<unsigned int> _elementTags;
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
      _elementsNode0.reserve(_elementsNode0.size() + numElem);
      _elementsNode1.reserve(_elementsNode1.size() + numElem);
      _elementsNode2.reserve(_elementsNode2.size() + numElem);
      unsigned int numNode0;
      unsigned int numNode1;
      unsigned int numNode2;
      for (int i = 0; i < numElem; i++) {
        numNode0 = _renameNode(nodeElem[3 * i], nodeConnectGmshMeshToBemppMesh);
        numNode1 =
            _renameNode(nodeElem[3 * i + 1], nodeConnectGmshMeshToBemppMesh);
        numNode2 =
            _renameNode(nodeElem[3 * i + 2], nodeConnectGmshMeshToBemppMesh);
        _elementsNode0.push_back(numNode0);
        _elementsNode1.push_back(numNode1);
        _elementsNode2.push_back(numNode2);
        _elementTags.push_back(elementTags[0][i]);
      }
    }
    _nodesCoordX.reserve(nodeConnectGmshMeshToBemppMesh.size());
    _nodesCoordY.reserve(nodeConnectGmshMeshToBemppMesh.size());
    _nodesCoordZ.reserve(nodeConnectGmshMeshToBemppMesh.size());
    for (unsigned int i = 0; i < nodeConnectGmshMeshToBemppMesh.size(); i++) {
      std::vector<double> coord;
      std::vector<double> parametricCoord;
      gmsh::model::mesh::getNode(_nodeConnectBemppMeshToGmshMesh[i], coord,
                                 parametricCoord);
      _nodesCoordX.push_back(coord[0]);
      _nodesCoordY.push_back(coord[1]);
      _nodesCoordZ.push_back(coord[2]);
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
  const std::vector<unsigned int> &getElementTag() const {
    return _elementTags;
  }
  const std::unordered_map<unsigned int, unsigned int> &
  getnodeConnectBemppMeshToGmshMesh() const {
    return _nodeConnectBemppMeshToGmshMesh;
  }
  const std::vector<double> &getnodesCoordX() const { return _nodesCoordX; }
  const std::vector<double> &getnodesCoordY() const { return _nodesCoordY; }
  const std::vector<double> &getnodesCoordZ() const { return _nodesCoordZ; }
  static void generateKeysFromNumEdges(const std::vector<int> &numEdges,
                                       std::vector<std::pair<int, int>> &keys) {
    keys.resize(numEdges.size());
    for (unsigned int i = 0; i < numEdges.size(); i++) {
      keys[i] = std::pair<int, int>(1, numEdges[i]);
    }
  }
};


#pragma GCC visibility push(hidden)
class BemFormulationBempp
    : public gmshddm::bem::BemFormulation<std::complex<double>> {
private:
  bool _firstIt;
  std::string _name;
  pybind11::module _bem;
  gmshfem::field::FieldInterface<std::complex<double>> *_H;
  BemppMesh _surfaceMesh;
  std::vector<std::pair<int, int>> _keysFollowingBemDofOrder;
  std::complex<double> _Zi;
  std::complex<double> _Ze;
  double _ke;
  gmshfem::field::FieldInterface<std::complex<double>> *_interfaceFieldG;
  std::vector<double> _ChangeOfBasisVectorBemToGmsh;

public:
  BemFormulationBempp(
      const std::string &name,
      gmshfem::field::FieldInterface<std::complex<double>> *H,
      const BemppMesh &surfaceMesh, const std::complex<double> &Zi,
      const std::complex<double> &Ze, const double &ke,
      gmshfem::field::FieldInterface<std::complex<double>> *g)
      : gmshddm::bem::BemFormulation<std::complex<double>>(name),_firstIt(true), _H(H),
        _surfaceMesh(surfaceMesh), _Zi(Zi), _Ze(Ze), _ke(ke),
        _interfaceFieldG(g), _ChangeOfBasisVectorBemToGmsh() {
    // load our bem.py module
    _bem = pybind11::module::import("bem");
  }
  gmshfem::common::Timer
  pre(const gmshfem::problem::DofsSort::Algorithm algo =
          gmshfem::common::Options::instance()->dofsSortAlgorithm) {
    msg::info << "Bem pre-process" << _name << "..." << msg::endl;
    gmshfem::common::Timer time;
    time.tick();

    if (_firstIt) {
      _bem.attr("pre")(
          _ke, _surfaceMesh.getElementsNode0(), _surfaceMesh.getElementsNode1(),
          _surfaceMesh.getElementsNode2(), _surfaceMesh.getnodesCoordX(),
          _surfaceMesh.getnodesCoordY(), _surfaceMesh.getnodesCoordZ(), _Zi,
          _Ze, _surfaceMesh.getElementTag(),
          _surfaceMesh.getnodeConnectBemppMeshToGmshMesh());

      pybind11::object edgeNumFollowingBemDofOrderPython =
          _bem.attr("getEdgeNumInBemDofOrder")();
      std::vector<int> GmshGlobalEdgeNumFollowingBemDofOrder =
          pybind11::cast<std::vector<int>>(edgeNumFollowingBemDofOrderPython);
      pybind11::object ChangeOfBasisVectorPython =
          _bem.attr("getChangeOfBasisVector")();
      _ChangeOfBasisVectorBemToGmsh =
          pybind11::cast<std::vector<double>>(ChangeOfBasisVectorPython);
      _bem.attr("clearGlobalVariable")();
      BemppMesh::generateKeysFromNumEdges(GmshGlobalEdgeNumFollowingBemDofOrder,
                                          _keysFollowingBemDofOrder);
      for (unsigned int i = 0; i < _keysFollowingBemDofOrder.size(); ++i) {
        dofs::UnknownDof *dof =
            new dofs::UnknownDof(_keysFollowingBemDofOrder[i].first +
                                     GMSHFEM_DOF_FIELD_OFFSET * _H->tag(),
                                 _keysFollowingBemDofOrder[i].second);
        dof->numDof(i + 1);
        _H->setDof(dof);
      }
      _firstIt = false;
      time.tock();
      msg::info << _keysFollowingBemDofOrder.size()
                << " unknown dofs created in " << time << "s:" << msg::endl;
    } else {
      time.tock();
      msg::info << "pre() is done 3 times for fem part !<<<========"
                << msg::endl;
    }

    return time;
  }

  gmshfem::common::Timer solve(const bool reusePreconditioner = false) {
    msg::info << "bem solve" << msg::endl;
    gmshfem::common::Timer time;
    time.tick();
    unsigned int nDof = _keysFollowingBemDofOrder.size();
    std::vector<std::complex<double>> g_gmshfem(nDof);
    std::vector<std::complex<double>> g_bem;
    g_bem.resize(nDof);
    _interfaceFieldG->getValues(_keysFollowingBemDofOrder, g_gmshfem, 0,
                                _keysFollowingBemDofOrder.size());
    // low order basis Hdiv in gmshfem (ei low order hcurl basis): n^ei
    // low order basis Hdiv in bempp (ei low order hcurl basis): ei^n
    for (unsigned int i = 0; i < nDof; i++) {
      g_bem[i] = -g_gmshfem[i] *
                 _ChangeOfBasisVectorBemToGmsh[i]; // base Hdiv gmshfem: n^e
    }
    pybind11::object HbemPython = _bem.attr("solveIE")(
        g_bem, _physicalSourceForIE, _artificialSourceForIE, _Zi);
    std::vector<std::complex<double>> H_bem =
        pybind11::cast<std::vector<std::complex<double>>>(HbemPython);
    std::vector<std::complex<double>> H_gmshfem(nDof);
    for (unsigned int i = 0; i < nDof; i++) {
      H_gmshfem[i] = H_bem[i] / _ChangeOfBasisVectorBemToGmsh[i];
    }
    _H->assignValues(H_gmshfem);
    time.tock();
    msg::info << "bem solve in " << time << "s" << msg::endl;
    return time;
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
   * input Data
   ****/
  double pi = 3.14159265359;
  double epsrext = 1;
  double murext = 1;
  double epsrint = 4;
  double murint = 1;
  double mu0 = 4 * pi * 1e-7;
  double eps0 = 8.854187817e-12;
  double muext = murext * mu0;
  double epsext = eps0 * epsrext;
  double muint = murint * mu0;
  double epsint = eps0 * epsrint;
  double frequency = 10. / (2. * pi * std::sqrt(epsint * muint));
  double w = 2 * pi * frequency;
  std::complex<double> im(0., 1.);
  std::complex<double> k1e = im * w * epsext;
  std::complex<double> k2e = im * w * muext;
  double ke = std::sqrt(real(-k1e * k2e));
  std::complex<double> k1i = im * w * epsint;
  std::complex<double> k2i = im * w * muint;
  double ki = std::sqrt(real(-k1i * k2i));
  double Zi = std::sqrt(muint / epsint);
  double Ze = std::sqrt(muext / epsext);
  double tagSurface = 11;
  double r = 1;
  std::string gauss = "Gauss8";
  int FEorder = 0;
  gmshDdm.userDefinedParameter(r, "r");
  gmshDdm.userDefinedParameter(gauss, "gauss");
  gmshDdm.userDefinedParameter(FEorder, "FEorder");
  double GMRESTol = 4;
  double pointsByWl = 10.;
  gmshDdm.userDefinedParameter(pointsByWl, "pointsByWl");
  double lc = 2 * pi / (pointsByWl * std::max(ki, ke));
  gmshDdm.userDefinedParameter(GMRESTol, "gmrestol");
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
  // gmsh::fltk::run();
  //gmsh::write("mesh.msh");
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
  msg::info << " - Ze : " << Ze << msg::endl;
  msg::info << " - Zi : " << Zi << msg::endl;
  msg::info << " - FEOrder = " << FEorder << "" << msg::endl;
  msg::info << " Mesh properties:" << msg::endl;
  msg::info << " - Approximate number of points by wavelength = " << pointsByWl
            << "" << msg::endl;
  msg::info << " GMRES tolerance:" << msg::endl;
  msg::info << " - " << GMRESTol << msg::endl;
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
      H("H", omega | sigma,
        gmshfem::field::FunctionSpaceTypeForm1::HierarchicalHCurl, FEorder);
  gmshddm::field::InterfaceField<std::complex<double>,
                                 gmshfem::field::Form::Form2>
      g("g", sigma, gmshfem::field::FunctionSpaceTypeForm2::P_HierarchicalHCurl,
        0);
  // Define subdomain formulations
  std::vector<gmshfem::problem::Formulation<std::complex<double>> *> vol(2);
  vol[0] = new gmshfem::problem::Formulation<std::complex<double>>("int");
  vol[1] = new BemFormulationBempp("ext", &H(1), surfaceMesh, Zi, Ze, ke,
                                       &g(0, 1));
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
  VectorFunction<std::complex<double>> n = normal<std::complex<double>>();
  // Tell to the formulation that g is field that have to be exchanged between
  // subdomains
  formulation.addInterfaceField(g);
  formulation(0).galerkin(curl(dof(H(0))), curl(tf(H(0))), omega(0), gauss);
  formulation(0).galerkin(-ki * ki * dof(H(0)), tf(H(0)), omega(0), gauss);
  formulation(0).galerkin(im * ki * Ze / Zi *
                              (n % formulation.artificialSource(g(1, 0))),
                          tf(H(0)), sigma(0, 1), gauss);
  /*formulation(0).galerkin(-im*ki*Zi/Ze* n % (dof(E(0)) % n) , tf(E(0)),
                          sigma(0, 1), gauss);*/
  formulation(0).galerkin(-im * ki * Ze / Zi * dof(H(0)), tf(H(0)), sigma(0, 1),
                          gauss);

  // INTERFACE TERMS

  formulation(1, 0).galerkin(dof(g(1, 0)), tf(g(1, 0)), sigma(1, 0), gauss);
  formulation(1, 0).galerkin(Zi / Ze * formulation.artificialSource(g(0, 1)),
                             tf(g(1, 0)), sigma(1, 0), gauss);
  formulation(1, 0).galerkin(-(1 + Zi / Ze) * (H(1) % n), tf(g(1, 0)),
                             sigma(1, 0), gauss);

  formulation(0, 1).galerkin(dof(g(0, 1)), tf(g(0, 1)), sigma(0, 1), gauss);
  formulation(0, 1).galerkin(Ze / Zi * formulation.artificialSource(g(1, 0)),
                             tf(g(0, 1)), sigma(0, 1), gauss);
  formulation(0, 1).galerkin(-(1 + Ze / Zi) * (H(0) % n), tf(g(0, 1)),
                             sigma(0, 1), gauss);

  // Solve the DDM formulation
  formulation.pre();
  formulation.solve("gmres", pow(10, -GMRESTol));
  /****
   * L2 relative error
   ******/
  AnalyticalFunction<maxwell3D::JElectricSurfaceCurrent<std::complex<double>>>
      Jexact(ki, ke, k2i, k2e, r);
  msg::info << "L_2 relative error, J : " << msg::endl;
  msg::info << sqrt(integrate(pow(abs(xComp(Jexact) - xComp(H(1) % n)), 2) +
                                  pow(abs(yComp(Jexact) - yComp(H(1) % n)), 2) +
                                  pow(abs(zComp(Jexact) - zComp(H(1) % n)), 2),
                              omega(1), gauss) /
                    integrate(pow(abs(xComp(Jexact)), 2) +
                                  pow(abs(yComp(Jexact)), 2) +
                                  pow(abs(zComp(Jexact)), 2),
                              omega(1), gauss))
            << msg::endl;
//Formulation for E
gmshfem::problem::Formulation< std::complex< double > > formulationE("E");
Field< std::complex< double >, Form::Form1 > E("E", omega(0) | sigma(0,1), gmshfem::field::FunctionSpaceTypeForm1::HierarchicalHCurl, FEorder);
formulationE.galerkin(curl(dof(E)), curl(tf(E)), omega(0), gauss);
formulationE.galerkin(-ki * ki * dof(E), tf(E), omega(0), gauss);
formulationE.galerkin(-im * ki * Zi * H(1)%n , tf(E),
                        sigma(0,1), gauss);
formulationE.pre();
formulationE.assemble();
formulationE.solve();
AnalyticalFunction<maxwell3D::MMagneticSurfaceCurrent<std::complex<double>>>
    Mexact(ki, ke, k2i, k2e, r);
msg::info << "L_2 relative error M : " << msg::endl;
msg::info << sqrt(integrate(pow(abs(xComp(Mexact) - xComp(E % n)), 2) +
                                pow(abs(yComp(Mexact) - yComp(E % n)), 2) +
                                pow(abs(zComp(Mexact) - zComp(E % n)), 2),
                            omega(1), gauss) /
                  integrate(pow(abs(xComp(Mexact)), 2) +
                                pow(abs(yComp(Mexact)), 2) +
                                pow(abs(zComp(Mexact)), 2),
                            omega(1), gauss))
          << msg::endl;
  return 0;
}
