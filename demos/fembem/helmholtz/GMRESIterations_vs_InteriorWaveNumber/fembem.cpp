#include <pybind11/complex.h>
#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include "PGFPlotsio.h"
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
    keys.resize(numNodes.size());
    for (unsigned int i = 0; i < numNodes.size(); i++) {
      keys[i] = std::pair<int, int>(0, numNodes[i]);
    }
  }
};
#pragma GCC visibility push(hidden)
class BemFormulation
    : public gmshfem::problem::Formulation<std::complex<double>> {
private:
  std::string _name;
  pybind11::module _bem;
  gmshfem::field::FieldInterface<std::complex<double>> *_u;
  BemppMesh _surfaceMesh;
  std::vector<std::pair<unsigned int, unsigned int>>
      _mappingBemDofToGmshDofFieldu;
  std::vector<std::pair<unsigned int, unsigned int>>
      _mappingBemDofToGmshDofFieldg;
  std::vector<std::pair<int, int>> _keys;
  std::complex<double> _kint0;
  std::complex<double> _rho0;
  double _kout;
  gmshfem::field::FieldInterface<std::complex<double>> *_interfaceFieldG;
  bool _physicalSourceForIE;
  bool _artificialSourceForIE;

public:
  BemFormulation(const std::string &name,
                 gmshfem::field::FieldInterface<std::complex<double>> *u,
                 const BemppMesh &surfaceMesh, const std::complex<double> &kint0,
                 const std::complex<double> &rho0,const double &kout,
                 gmshfem::field::FieldInterface<std::complex<double>> *g)
      : gmshfem::problem::Formulation<std::complex<double>>(name), _u(u),
        _surfaceMesh(surfaceMesh), _mappingBemDofToGmshDofFieldu(),
        _mappingBemDofToGmshDofFieldg(), _kint0(kint0),_rho0(rho0),_kout(kout), _interfaceFieldG(g),
        _physicalSourceForIE(false), _artificialSourceForIE(false) {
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
    std::vector<unsigned int> numNodesGmshInBemDofOrder;
    _surfaceMesh.numNodesGmshInBemDofOrder(numNodesGmshInBemDofOrder);
    BemppMesh::generateKeysFromNumNodes(numNodesGmshInBemDofOrder, _keys);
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
    _interfaceFieldG->getIndices(_keys, _mappingBemDofToGmshDofFieldg, 0,
                                 _keys.size());
    double rayon=1;
    _bem.attr("pre")(
        _kout, _surfaceMesh.getElementsNode0(), _surfaceMesh.getElementsNode1(),
        _surfaceMesh.getElementsNode2(), _surfaceMesh.getnodesCoordX(),
        _surfaceMesh.getnodesCoordY(), _surfaceMesh.getnodesCoordZ(), _kint0,_rho0,_keys,rayon);
    time.tock();
    msg::info << _mappingBemDofToGmshDofFieldu.size()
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
    unsigned int nDofInBoundaryP1 = _mappingBemDofToGmshDofFieldg.size();
    std::vector<std::complex<double>> g_gmshfem(nDofInBoundaryP1);
    std::vector<std::complex<double>> g_bem;
    g_bem.resize(nDofInBoundaryP1);
    _interfaceFieldG->getValues(_keys, g_gmshfem, 0, _keys.size());
    for (unsigned int i = 0; i < nDofInBoundaryP1; i++) {
      g_bem[i] = g_gmshfem[_mappingBemDofToGmshDofFieldg[i].first];
    }
    pybind11::object res = _bem.attr("solveIE")(
        g_bem, _physicalSourceForIE, _artificialSourceForIE);
    std::vector<std::complex<double>> u_bem =
        pybind11::cast<std::vector<std::complex<double>>>(res);
    std::vector<std::complex<double>> u_gmshfem(nDofInBoundaryP1);
    for (unsigned int i = 0; i < nDofInBoundaryP1; i++) {
      u_gmshfem[_mappingBemDofToGmshDofFieldu[i].first] = u_bem[i];
    }
    _u->assignValues(u_gmshfem);
    time.tock();
    msg::info << "bem solve in " << time << "s"<< msg::endl;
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
   * Data input
   ****/
  double pi = 3.14159265359;
  double r = 1;
  std::string gauss = "Gauss6";
  double kout = 10;
  double rho0=5;
  int tagSurface = 11;
  int padeOrder = 4;
  double angle = pi / 2.;
  double numberOfPoints=20.;
  int FEorderMax=3;
  std::complex<double> im(0., 1.);
  gmshDdm.userDefinedParameter(r, "r");
  gmshDdm.userDefinedParameter(gauss, "gauss");
  gmshDdm.userDefinedParameter(kout, "kout");
  ScalarFunction<std::complex<double>> rhoXYZ=2*rho0*exp(-log(2)*(pow(x<std::complex<double>>(),2)+pow(y<std::complex<double>>(),2)+pow(z<std::complex<double>>(),2))/(r*r));
  std::vector<Color> vectorColor{
      Color::black(),   Color::blue(),   Color::red(),    Color::green()};
  PGFPlotsio latexPlot("Number of GMRES iterations vs the interior wavenumber (FEM-BEM weak coupling)");
  int it=0;
  for(int FEorder=2;FEorder<=FEorderMax;FEorder++){
    for(int DtNApprox=0;DtNApprox<2;DtNApprox++){
      std::vector<double> interiorWaveNumber(numberOfPoints);
      std::vector<double> GMRESIterations(numberOfPoints);
      for(double kint0 = 1.;kint0<=numberOfPoints;kint0++){
        interiorWaveNumber[int(kint0)-1]=kint0;
        double lc = 2 * pi / (5. * std::max(kint0, kout));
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
         ScalarFunction<std::complex<double>> kintXYZ=kint0*exp(-(pow(x<std::complex<double>>(),2)+pow(y<std::complex<double>>(),2)+pow(z<std::complex<double>>(),2)));
         ScalarFunction<std::complex<double>> TpXYZ = im * kintXYZ * rhoXYZ;
         msg::info << "********************************" << msg::endl;
         msg::info << " Wave properties:" << msg::endl;
         msg::info << " - kint0 = " << kint0 << " [1/m]." << msg::endl;
         msg::info << " - kout = " << kout << " [1/m]." << msg::endl;
         msg::info << " Problem properties:" << msg::endl;
         msg::info << " - FEOrder = " << FEorder << "" << msg::endl;
         msg::info << " - sphere scattering by a plan wave." << msg::endl;
         msg::info << " - using "
                   << (DtNApprox == 0? "low Order approximation": "Padé approximation") << msg::endl;
         msg::info << "********************************" << msg::endl;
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
         vol[0] = new gmshfem::problem::Formulation<std::complex<double>>("int");
         vol[1] = new BemFormulation("ext", &u(1), surfaceMesh, kint0,rho0, kout, &g(0, 1));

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

         formulation(0).galerkin(rhoXYZ * grad(dof(u(0))), grad(tf(u(0))), omega(0), gauss);
         formulation(0).galerkin(-rhoXYZ * pow(kintXYZ,2)  * dof(u(0)), tf(u(0)), omega(0), gauss);
         formulation(0).galerkin(formulation.artificialSource(-g(1, 0)), tf(u(0)),
                                 sigma(0, 1), gauss);
         // INTERFACE TERMS
         formulation(1, 0).galerkin(TpXYZ * u(1), tf(g(1, 0)), sigma(1, 0), gauss);
         formulation(1, 0).galerkin(dof(g(1, 0)), tf(g(1, 0)), sigma(1, 0), gauss);
         formulation(1, 0).galerkin(-formulation.artificialSource(g(0, 1)),
                                    tf(g(1, 0)), sigma(1, 0), gauss);
         formulation(0, 1).galerkin(-TpXYZ * u(0), tf(g(0, 1)), sigma(0, 1), gauss);
         formulation(0, 1).galerkin(dof(g(0, 1)), tf(g(0, 1)), sigma(0, 1), gauss);
         formulation(0, 1).galerkin(formulation.artificialSource(-g(1, 0)),
                                    tf(g(0, 1)), sigma(0, 1), gauss);
         std::vector<FieldInterface<std::complex<double>> *> fieldBucket;
         if (DtNApprox == 0) {
           std::complex<double> Tm = -im * kout;
           formulation(0).galerkin(Tm * dof(u(0)), tf(u(0)), sigma(0, 1), gauss);
           // INTERFACE TERMS
           formulation(0, 1).galerkin(Tm * u(0), tf(g(0, 1)), sigma(0, 1), gauss);
           formulation(1, 0).galerkin(-Tm * u(1), tf(g(1, 0)), sigma(1, 0), gauss);
         }
         // Artificial source
         else if (DtNApprox==1) {

           const double M = 2. * padeOrder + 1.;
           std::complex<double> exp1 =
               std::complex<double>(std::cos(-angle / 2), std::sin(-angle / 2));
           std::complex<double> expC =
               std::complex<double>(std::cos(angle / 2.), std::sin(angle / 2.));
           std::complex<double> exp3 =
               std::complex<double>(std::cos(-angle), std::sin(-angle));
           std::complex<double> R0 = expC;
           std::vector<std::complex<double>> Aj(padeOrder, 0.);
           std::vector<std::complex<double>> Bj(padeOrder, 0.);
           std::complex<double> kepsilonsquare = std::complex<double>(
               kout, 0.4 * pow(kout, 1. / 3.) * pow((1 / r), 2. / 3.));
           kepsilonsquare *= kepsilonsquare;
           for (int i = 0; i < padeOrder; i++) {
             std::complex<double> aj = std::sin((i + 1) * pi / M);
             aj = aj * aj * 2. / M;
             std::complex<double> bj = std::cos((i + 1) * pi / M);
             bj *= bj;
             std::complex<double> den = 1. + bj * (exp3 - 1.);
             Aj[i] = exp1 * aj / (den * den);
             Bj[i] = exp3 * bj / den;
             R0 += Aj[i] / Bj[i] + expC * aj * (exp3 - 1.) / den;
           }
           // Auxilary fields
           std::vector<Field<std::complex<double>, Form::Form0> *> phi01;
           for (int i = 0; i < padeOrder; ++i) {
             phi01.push_back(new Field<std::complex<double>, Form::Form0>(
                 "phi01_" + std::to_string(i), sigma(0, 1),
                 gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1, 1));
             fieldBucket.push_back(phi01.back());
           }
           // Boundary conditions
           formulation(0).galerkin(-im * kout * R0 * dof(u(0)), tf(u(0)), sigma(0, 1),
                                   gauss);
           for (int i = 0; i < padeOrder; ++i) {
             // Boundary conditions
             formulation(0).galerkin(im * kout * Aj[i] / Bj[i] * dof(*phi01[i]),
                                     tf(u(0)), sigma(0, 1), gauss);
             // Auxiliary equations
             formulation(0).galerkin(dof(*phi01[i]), tf(*phi01[i]), sigma(0, 1),
                                     gauss);
             formulation(0).galerkin(-Bj[i] / kepsilonsquare * grad(dof(*phi01[i])),
                                     grad(tf(*phi01[i])), sigma(0, 1), gauss);
             formulation(0).galerkin(-dof(u(0)), tf(*phi01[i]), sigma(0, 1), gauss);
           }
           // INTERFACE TERMS
           formulation(0, 1).galerkin(-im * kout * R0 * u(0), tf(g(0, 1)), sigma(0, 1),
                                      gauss);
           for (int i = 0; i < padeOrder; ++i) {
             formulation(0, 1).galerkin(im * kout * Aj[i] / Bj[i] * (*phi01[i]),
                                        tf(g(0, 1)), sigma(0, 1), gauss);
           }

           formulation(1, 0).galerkin(im * kout * R0 * u(1), tf(g(1, 0)), sigma(1, 0),
                                      gauss);
           // Auxilary fields
           std::vector<Field<std::complex<double>, Form::Form0> *> phi10;
           for (int i = 0; i < padeOrder; ++i) {
             phi10.push_back(new Field<std::complex<double>, Form::Form0>(
                 "phi10_" + std::to_string(i), sigma(1, 0),
                 gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1, 1));
             fieldBucket.push_back(phi10.back());
           }
           for (int i = 0; i < padeOrder; ++i) {
             formulation(1, 0).galerkin(-im * kout * Aj[i] / Bj[i] * dof(*phi10[i]),
                                        tf(g(1, 0)), sigma(1, 0), gauss);
             // Auxiliary equations
             formulation(1, 0).galerkin(dof(*phi10[i]), tf(*phi10[i]), sigma(1, 0),
                                        gauss);
             formulation(1, 0).galerkin(-Bj[i] / kepsilonsquare * grad(dof(*phi10[i])),
                                        grad(tf(*phi10[i])), sigma(1, 0), gauss);
             formulation(1, 0).galerkin(-u(1), tf(*phi10[i]), sigma(1, 0), gauss);
           }
         }
         // Solve the DDM formulation
         formulation.pre();
         formulation.solve("gmres");
         for (unsigned int i = 0; i < fieldBucket.size(); ++i) {
           delete fieldBucket[i];
         }

           std::vector< double>  relativeResidual=formulation.relativeResidual();
          GMRESIterations[int(kint0)-1]=relativeResidual.size();
      }
      Curve<double> curve;
      std::string loworder="$(\\Lambda_{+}^{0};\\Lambda_{-}^{0})_{FE order "+std::to_string(FEorder)+"}$";
      std::string pade="$(\\Lambda_{+}^{sq};\\Lambda_{-}^{0})_{FE order "+std::to_string(FEorder)+"}$";
      std::string DtNapproximationName= (DtNApprox == 0? loworder: pade);
    //  DtNapproximationName=DtNapproximationName+", FE order"+std::to_string(FEorder);
      curve.setName(DtNapproximationName);
      curve.setData(interiorWaveNumber, GMRESIterations);
      curve.setMark("+");
      curve.setColor(
          vectorColor[it % vectorColor.size()]);
          it++;
      curve.setLineStyle("dashed");
      latexPlot.addCurve(curve);
    }
  }
  latexPlot.xLabel("Maximum interior wavenumber");
  latexPlot.yLabel("Number of GMRE iterations");
  latexPlot.legendPos("outer north east");
  latexPlot.printLegend(true);
  latexPlot.grid(true);
  latexPlot.write(true);
  latexPlot.close();




  return 0;
}
