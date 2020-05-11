#include <pybind11/complex.h>
#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include "AnalyticalFunction.h"
#include "gmsh.h"
#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshfem/Message.h>

using namespace gmshfem;
using namespace gmshfem::common;
using namespace gmshfem::problem;
using namespace gmshfem::domain;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::analytics;
using namespace gmshfem::post;
using namespace gmshfem::equation;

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
  std::unordered_map<unsigned int, unsigned int> _mappingNumDofBemToNumNodeBem;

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
    _mappingNumDofBemToNumNodeBem.reserve(
        _nodeConnectBemppMeshToGmshMesh.size());
    for (unsigned int i = 0; i < _nodeConnectBemppMeshToGmshMesh.size(); i++) {
      _mappingNumDofBemToNumNodeBem[i] = i; // Id for bempp
    }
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
  const std::unordered_map<unsigned int, unsigned int> &
  getNodeConnectBemppMeshToGmshMesh() const {
    return _nodeConnectBemppMeshToGmshMesh;
  }
  void numNodesGmshInBemDofOrder(
      std::vector<unsigned int> &numNodesGmshInBemDofOrder) {

    numNodesGmshInBemDofOrder.resize(_nodeConnectBemppMeshToGmshMesh.size());
    for (unsigned int i = 0; i < _nodeConnectBemppMeshToGmshMesh.size(); i++) {
      numNodesGmshInBemDofOrder[i] =
          _nodeConnectBemppMeshToGmshMesh[_mappingNumDofBemToNumNodeBem[i]];
    }
  }
  static void
  generateKeysFromNumNodes(const std::vector<unsigned int> &numNodes,
                           std::vector<std::pair<int, int>> &keys) {
    keys.reserve(numNodes.size());
    for (unsigned int i = 0; i < numNodes.size(); i++) {
      keys.push_back(std::pair<int, int>(0, numNodes[i]));
    }
  }
};

class BemFormulation
    : public gmshfem::problem::Formulation<std::complex<double>> {
private:
  std::string _name;
  pybind11::module _bem;
  gmshfem::field::FieldInterface<std::complex<double>> *_u;
  BemppMesh _surfaceMesh;
  std::vector<std::pair<unsigned int, unsigned int>> _mappingBemDofToGmshDofFieldu;
  std::vector<std::pair<unsigned int, unsigned int>> _mappingBemDofToGmshDofFieldg;
  std::vector<std::pair<int, int>> _keys;
  std::complex<double> _Tp;
  double _kout;
  std::string _solverType;
  gmshfem::field::FieldInterface<std::complex<double>> *_interfaceFieldG;
  bool _physicalSourceForIE;
  bool _artificialSourceForIE;

public:
  BemFormulation(const std::string &name,
                 gmshfem::field::FieldInterface<std::complex<double>> *u,
                 const BemppMesh &surfaceMesh, const std::complex<double> &Tp,
                 const double &kout, const std::string &solverType,
                 gmshfem::field::FieldInterface<std::complex<double>> *g)
      : gmshfem::problem::Formulation<std::complex<double>>(name), _u(u),
        _surfaceMesh(surfaceMesh), _mappingBemDofToGmshDofFieldu(),_mappingBemDofToGmshDofFieldg(), _Tp(Tp),
        _kout(kout), _solverType(solverType), _interfaceFieldG(g),
        _physicalSourceForIE(false), _artificialSourceForIE(false) {
    // load our bem.py module
    std::vector<unsigned int> numNodesGmshInBemDofOrder;
    _surfaceMesh.numNodesGmshInBemDofOrder(numNodesGmshInBemDofOrder);
    BemppMesh::generateKeysFromNumNodes(numNodesGmshInBemDofOrder, _keys);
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
    for (unsigned int i = 0; i < _keys.size(); ++i) {
      dofs::UnknownDof<scalar::Precision<std::complex<double>>> *dof =
          new dofs::UnknownDof<scalar::Precision<std::complex<double>>>(
              _keys[i].first + GMSHFEM_DOF_FIELD_OFFSET * _u->tag(),
              _keys[i].second);
      dof->numDof(i + 1);
      _u->setDof(dof);
    }
    _mappingBemDofToGmshDofFieldu.resize(_keys.size());
    _mappingBemDofToGmshDofFieldg.resize(_keys.size());
    _u->getIndices(_keys, _mappingBemDofToGmshDofFieldu, 0, _keys.size());
    _interfaceFieldG->getIndices(_keys, _mappingBemDofToGmshDofFieldg, 0, _keys.size());
    _bem.attr("pre")(
        _kout, _surfaceMesh.getElementsNode0(), _surfaceMesh.getElementsNode1(),
        _surfaceMesh.getElementsNode2(), _surfaceMesh.getnodesCoordX(),
        _surfaceMesh.getnodesCoordY(), _surfaceMesh.getnodesCoordZ(), _Tp);
    time.tock();
    msg::info << _mappingBemDofToGmshDofFieldu.size() << " unknown dofs created in "
              << time << "s:" << msg::endl;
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
    unsigned int nDofInBoundaryP1 = _mappingBemDofToGmshDofFieldg.size();
    std::vector<std::complex<double>> g_gmshfem(nDofInBoundaryP1);
    std::vector<std::complex<double>> g_bem;
    g_bem.resize(nDofInBoundaryP1);
    _interfaceFieldG->getValues(_keys, g_gmshfem, 0, _keys.size());
    for (unsigned int i = 0; i < nDofInBoundaryP1; i++) {
      g_bem[i] = g_gmshfem[_mappingBemDofToGmshDofFieldg[i].first];
    }
    pybind11::object res = _bem.attr("solveIE")(
        g_bem, _solverType, _physicalSourceForIE, _artificialSourceForIE);
    std::vector<std::complex<double>> u_bem =
        pybind11::cast<std::vector<std::complex<double>>>(res);
    std::vector<std::complex<double>> u_gmshfem(nDofInBoundaryP1);
    for (unsigned int i = 0; i < nDofInBoundaryP1; i++) {
      u_gmshfem[_mappingBemDofToGmshDofFieldu[i].first] = u_bem[i];
    }
    _u->assignValues(u_gmshfem);
    time.tock();
    return time;
  }
};

int main(int argc, char **argv) {

  gmshddm::common::GmshDdm gmshDdm(argc, argv);
  /****
   *  start python interpreter
   ****/
  pybind11::scoped_interpreter guard{};

  /****
   * Data input
   ****/

  int nDom = 2;
  double r = 1;
  double lc = 0.8;
  std::string gauss = "Gauss10";
  double kint = 3;
  double kout = 1;
  int tagSurface = 11;
  std::string bemSolverType = "gmres";
  int FEorder = 1;
  gmshDdm.userDefinedParameter(nDom, "nDom");
  gmshDdm.userDefinedParameter(r, "r");
  gmshDdm.userDefinedParameter(lc, "lc");
  gmshDdm.userDefinedParameter(gauss, "gauss");
  gmshDdm.userDefinedParameter(kint, "kint");
  gmshDdm.userDefinedParameter(kout, "kout");
  gmshDdm.userDefinedParameter(tagSurface, "tagSurface");
  gmshDdm.userDefinedParameter(bemSolverType, "bemSolverType");
  gmshDdm.userDefinedParameter(FEorder, "FEorder");
  std::complex<double> im(0., 1.);
  std::complex<double> Tm = -im * kout;
  std::complex<double> Tp = im * kint;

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
  // gmsh::write("mesh.msh");

  /****
   * create surface mesh
   ****/
  BemppMesh surfaceMesh(tagSurface);

  /****
   * ddm part
   ******/

  // create domain
  gmshddm::domain::Subdomain omega(2);
  gmshddm::domain::Interface sigma(2);
  omega(0) = gmshfem::domain::Domain(3, 1);
  omega(1) = gmshfem::domain::Domain(2, tagSurface);
  sigma(0, 1) = gmshfem::domain::Domain(2, tagSurface);
  sigma(1, 0) = gmshfem::domain::Domain(2, tagSurface);
  // Create fields
  gmshddm::field::SubdomainField<std::complex<double>,
                                 gmshfem::field::Form::Form0>
      u("u", omega | sigma,
        gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1, FEorder);
  gmshddm::field::InterfaceField<std::complex<double>,
                                 gmshfem::field::Form::Form0>
      g("g", sigma, gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1, 1);

  // Define subdomain formulations
  std::vector<gmshfem::problem::Formulation<std::complex<double>> *> vol(2);
  vol[0] = new gmshfem::problem::Formulation<std::complex<double>>("in");
  vol[1] = new BemFormulation("out", &u(1), surfaceMesh, Tp, kout,
                              bemSolverType, &g(0, 1));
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

  // Tell to the formulation that g is field that have to be exchanged between
  // subdomains
  formulation.addInterfaceField(g);

  // Add terms
  formulation(0).galerkin(grad(dof(u(0))), grad(tf(u(0))), omega(0), gauss);
  formulation(0).galerkin(-kint * kint * dof(u(0)), tf(u(0)), omega(0), gauss);
  // Artificial source
  formulation(0).galerkin(Tm * dof(u(0)), tf(u(0)), sigma(0, 1), gauss);
  formulation(0).galerkin(formulation.artificialSource(-g(1, 0)), tf(u(0)),
                          sigma(0, 1), gauss);

  // INTERFACE TERMS
  formulation(0, 1).galerkin(dof(g(0, 1)), tf(g(0, 1)), sigma(0, 1), gauss);
  formulation(0, 1).galerkin(formulation.artificialSource(-g(1, 0)),
                             tf(g(0, 1)), sigma(0, 1), gauss);
  formulation(0, 1).galerkin((Tm - Tp) * u(0), tf(g(0, 1)), sigma(0, 1), gauss);

  formulation(1, 0).galerkin(dof(g(1, 0)), tf(g(1, 0)), sigma(1, 0), gauss);
  formulation(1, 0).galerkin(-formulation.artificialSource(g(0, 1)),
                             tf(g(1, 0)), sigma(1, 0), gauss);
  formulation(1, 0).galerkin(-(Tm - Tp) * u(1), tf(g(1, 0)), sigma(1, 0),
                             gauss);

  // Solve the DDM formulation
 formulation.solve("gmres");

  /****
   * L2 relative error
   ******/
  AnalyticalFunction<
      helmholtz3D::transmissionScatteringByASphere<std::complex<double>>>
      solution(kint, kout, r);
  std::complex<double> num =
      integrate(pow(abs(solution - u(1)), 2), omega(1), gauss);
  std::complex<double> den = integrate(pow(abs(solution), 2), omega(1), gauss);
  msg::info << "L_2 relative error = " << sqrt(num / den) << msg::endl;
  gmshfem::post::save(u(0));
  return 0;
}
