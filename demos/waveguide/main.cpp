// -----------------------------------------------------------------------------
//
//  Gmsh C++ Box
//
//  Box
//
// -----------------------------------------------------------------------------

#include "gmsh.h"
#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshfem/Message.h>

using namespace gmshddm;
using namespace gmshddm::common;
using namespace gmshddm::domain;
using namespace gmshddm::problem;
using namespace gmshddm::field;

using namespace gmshfem;
using namespace gmshfem::domain;
using namespace gmshfem::equation;
using namespace gmshfem::problem;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;

int main(int argc, char **argv) {
  GmshDdm gmshDdm(argc, argv);
  int nDom = 3;

  //***************************************
  // Données d'entrée
  //***************************************
  double pi = 3.14159265359;
  double a = 0.05;
  double b = 0.05;
  double k = 10;
  double mode_m = 2.;
  double mode_n = 1.;
  int FEorder = 0;

  std::string gauss = "Gauss8";
  bool pade = true;
  gmshDdm.userDefinedParameter(pade, "pade");
  gmshDdm.userDefinedParameter(k, "k");
  gmshDdm.userDefinedParameter(FEorder, "FEorder");
  gmshDdm.userDefinedParameter(gauss, "gauss");

  double kx = mode_m * pi / a;
  double ky = mode_n * pi / b;
  double kc = sqrt(kx * kx + ky * ky);

  std::complex<double> im(0., 1.);

  std::complex<double> beta;
  if (-kc * kc + k * k >= 0) {
    beta = sqrt(-kc * kc + k * k);
  } else {
    beta = -im * sqrt(kc * kc - k * k);
  }
  // TM
  VectorFunction<std::complex<double>> Einc = vector<std::complex<double>>(
      im * beta * kx / (kc * kc) *
          cos<std::complex<double>>(kx * (x<std::complex<double>>() + 0.275)) *
          sin<std::complex<double>>(ky * (y<std::complex<double>>() + 0.275)),
      im * beta * ky / (kc * kc) *
          cos<std::complex<double>>(ky * (y<std::complex<double>>() + 0.275)) *
          sin<std::complex<double>>(kx * (x<std::complex<double>>() + 0.275)),
      sin<std::complex<double>>(kx * (x<std::complex<double>>() + 0.275)) *
          sin<std::complex<double>>(ky * (y<std::complex<double>>() + 0.275)));

  // Vecteur normal n
  VectorFunction<std::complex<double>> n = normal<std::complex<double>>();

  // Fonction nul
  VectorFunction<std::complex<double>> functionZero =
      vector<std::complex<double>>(0., 0., 0.);

  msg::info << "data has been download" << msg::endl;

  //***************************************
  // GEOMETRY & DOMAINS
  //***************************************
  gmsh::model::add("Box_2.0");

  // -----------------------------------------------------------------------------
  // Construction géométrique des objects
  // -----------------------------------------------------------------------------

  // Box 1
  int B1 = gmsh::model::occ::addBox(0, 0, 0, 1, 1, 0.3);

  // Box 2
  int B2 = gmsh::model::occ::addBox(0, 0, 0.3, 1, 1, 0.3);

  // Box 3 :3
  int B3 = gmsh::model::occ::addBox(0, 0, 0.6, 1, 1, 0.3);

  // Volume Entrée signal
  int BOX_entree = gmsh::model::occ::addBox(0.275, 0.275, 0, 0.1, 0.1, -0.2);

  // Volume Sortie signal
  int BOX_sortie = gmsh::model::occ::addBox(0.575, 0.575, 0.9, 0.1, 0.1, 0.2);

  // -----------------------------------------------------------------------------
  // Construction géométrique des liaisons
  // -----------------------------------------------------------------------------

  // Couche 1:  interfaces entre 2 matériaux diélectriques
  int disk1_couche1 = gmsh::model::occ::addDisk(0.75, 0.25, 0.3, 0.075, 0.075);
  int disk2_couche1 = gmsh::model::occ::addDisk(0.25, 0.75, 0.3, 0.075, 0.075);

  // Couche 2:  interfaces entre 2 matériaux diélectriques
  int disk1_couche2 = gmsh::model::occ::addDisk(0.25, 0.25, 0.6, 0.075, 0.075);
  int disk2_couche2 = gmsh::model::occ::addDisk(0.75, 0.75, 0.6, 0.075, 0.075);

  // Fragmentation de tous les objects, ceci permet de définir les surfaces
  // adéquates de l'object
  std::vector<std::pair<int, int>> surface_fragmentee;
  std::vector<std::vector<std::pair<int, int>>> surface_fragmentee_construction;
  gmsh::model::occ::fragment(
      {{2, disk1_couche2},
       {2, disk2_couche2},
       {2, disk1_couche1},
       {2, disk2_couche1}},
      {{3, B1}, {3, B2}, {3, B3}, {3, BOX_entree}, {3, BOX_sortie}},
      surface_fragmentee, surface_fragmentee_construction);

  gmsh::model::occ::synchronize();

  // -----------------------------------------------------------------------------
  // Groupement des volumes
  // -----------------------------------------------------------------------------

  // Box 1
  int Box1 = gmsh::model::addPhysicalGroup(3, {B1});
  gmsh::model::setPhysicalName(3, Box1, "Box1");

  // Box 2
  int Box2 = gmsh::model::addPhysicalGroup(3, {B2});
  gmsh::model::setPhysicalName(3, Box2, "Box2");

  // Box 3
  int Box3 = gmsh::model::addPhysicalGroup(3, {B3});
  gmsh::model::setPhysicalName(3, Box3, "Box3");

  // BOX_entree
  int box_entree = gmsh::model::addPhysicalGroup(3, {BOX_entree});
  gmsh::model::setPhysicalName(3, box_entree, "box_entree");

  // BOX_sortie
  int box_sortie = gmsh::model::addPhysicalGroup(3, {BOX_sortie});
  gmsh::model::setPhysicalName(3, box_sortie, "box_sortie");

  // -----------------------------------------------------------------------------
  // Définition des surfaces
  // -----------------------------------------------------------------------------

  // Frontières du Box 1
  std::vector<std::pair<int, int>> SurfacesBox1;
  gmsh::model::getBoundary({{3, B1}}, SurfacesBox1);

  // Frontères du Box 2
  std::vector<std::pair<int, int>> SurfacesBox2;
  gmsh::model::getBoundary({{3, B2}}, SurfacesBox2);

  // Frontères du Box 3
  std::vector<std::pair<int, int>> SurfacesBox3;
  gmsh::model::getBoundary({{3, B3}}, SurfacesBox3);

  // Frontères de BOX_entree
  std::vector<std::pair<int, int>> SurfacesBOXe;
  gmsh::model::getBoundary({{3, BOX_entree}}, SurfacesBOXe);

  // Frontères de BOX_sortie
  std::vector<std::pair<int, int>> SurfacesBOXs;
  gmsh::model::getBoundary({{3, BOX_sortie}}, SurfacesBOXs);

  // All surfaces
  std::vector<std::pair<int, int>> all_surfaces;
  gmsh::model::getEntities(all_surfaces, 2);

  // -----------------------------------------------------------------------------
  // Séparation des frontières : surfaces_contours, surface_E_BOX1,
  // surface_S_BOX3, surfaces_B1_B2, surfaces_B2_B3, surface_contours_B1,
  // surface_contours_B2 surface_contours_B3
  // -----------------------------------------------------------------------------

  // surface_E_BOX1
  std::vector<std::pair<int, int>> surface_E_BOX1;
  std::sort(SurfacesBox1.begin(), SurfacesBox1.end());
  std::sort(SurfacesBOXe.begin(), SurfacesBOXe.end());
  std::set_intersection(SurfacesBox1.begin(), SurfacesBox1.end(),
                        SurfacesBOXe.begin(), SurfacesBOXe.end(),
                        std::back_inserter(surface_E_BOX1));

  // surface_S_BOX3
  std::vector<std::pair<int, int>> surface_S_BOX3;
  std::sort(SurfacesBox3.begin(), SurfacesBox3.end());
  std::sort(SurfacesBOXs.begin(), SurfacesBOXs.end());
  std::set_intersection(SurfacesBox3.begin(), SurfacesBox3.end(),
                        SurfacesBOXs.begin(), SurfacesBOXs.end(),
                        std::back_inserter(surface_S_BOX3));

  // surfaces_B1_B2
  std::vector<std::pair<int, int>> surfaces_B1_B2;
  surfaces_B1_B2.push_back({2, disk1_couche1});
  surfaces_B1_B2.push_back({2, disk2_couche1});

  // surfaces_B2_B3
  std::vector<std::pair<int, int>> surfaces_B2_B3;
  surfaces_B2_B3.push_back({2, disk1_couche2});
  surfaces_B2_B3.push_back({2, disk2_couche2});

  // Les surfaces déjà comptabilisées
  std::vector<std::pair<int, int>> surfaces_less;
  surfaces_less.insert(surfaces_less.end(), surface_E_BOX1.begin(),
                       surface_E_BOX1.end());
  surfaces_less.insert(surfaces_less.end(), surface_S_BOX3.begin(),
                       surface_S_BOX3.end());
  surfaces_less.insert(surfaces_less.end(), surfaces_B1_B2.begin(),
                       surfaces_B1_B2.end());
  surfaces_less.insert(surfaces_less.end(), surfaces_B2_B3.begin(),
                       surfaces_B2_B3.end());

  // surfaces_contours
  std::vector<std::pair<int, int>> surfaces_contours;
  std::sort(surfaces_less.begin(), surfaces_less.end());
  std::sort(all_surfaces.begin(), all_surfaces.end());
  std::set_difference(all_surfaces.begin(), all_surfaces.end(),
                      surfaces_less.begin(), surfaces_less.end(),
                      std::back_inserter(surfaces_contours));

  // surface_contours_B1
  std::vector<std::pair<int, int>> surfaces_contours_B1;
  std::sort(SurfacesBox1.begin(), SurfacesBox1.end());
  std::sort(surfaces_contours.begin(), surfaces_contours.end());
  std::set_intersection(SurfacesBox1.begin(), SurfacesBox1.end(),
                        surfaces_contours.begin(), surfaces_contours.end(),
                        std::back_inserter(surfaces_contours_B1));

  // surface_contours_B2
  std::vector<std::pair<int, int>> surfaces_contours_B2;
  std::sort(SurfacesBox2.begin(), SurfacesBox2.end());
  std::sort(surfaces_contours.begin(), surfaces_contours.end());
  std::set_intersection(SurfacesBox2.begin(), SurfacesBox2.end(),
                        surfaces_contours.begin(), surfaces_contours.end(),
                        std::back_inserter(surfaces_contours_B2));

  // surface_contours_B3
  std::vector<std::pair<int, int>> surfaces_contours_B3;
  std::sort(SurfacesBox3.begin(), SurfacesBox3.end());
  std::sort(surfaces_contours.begin(), surfaces_contours.end());
  std::set_intersection(SurfacesBox3.begin(), SurfacesBox3.end(),
                        surfaces_contours.begin(), surfaces_contours.end(),
                        std::back_inserter(surfaces_contours_B3));

  // -----------------------------------------------------------------------------
  // Groupement des surfaces
  // -----------------------------------------------------------------------------

  // surface_E_BOX1
  std::vector<int> surface_E_BOX1_vec;
  for (std::size_t i = 0; i < surface_E_BOX1.size(); i++)
    surface_E_BOX1_vec.push_back(surface_E_BOX1[i].second);
  int surface_E_BOX1_groupe =
      gmsh::model::addPhysicalGroup(2, surface_E_BOX1_vec);
  gmsh::model::setPhysicalName(2, surface_E_BOX1_groupe, "surface_E_BOX1");

  // surface_S_BOX3
  std::vector<int> surface_S_BOX3_vec;
  for (std::size_t i = 0; i < surface_S_BOX3.size(); i++)
    surface_S_BOX3_vec.push_back(surface_S_BOX3[i].second);
  int surface_S_BOX3_groupe =
      gmsh::model::addPhysicalGroup(2, surface_S_BOX3_vec);
  gmsh::model::setPhysicalName(2, surface_S_BOX3_groupe, "surface_S_BOX3");

  // surfaces_B1_B2
  std::vector<int> surfaces_B1_B2_vec;
  for (std::size_t i = 0; i < surfaces_B1_B2.size(); i++)
    surfaces_B1_B2_vec.push_back(surfaces_B1_B2[i].second);
  int surfaces_B1_B2_groupe =
      gmsh::model::addPhysicalGroup(2, surfaces_B1_B2_vec);
  gmsh::model::setPhysicalName(2, surfaces_B1_B2_groupe, "surfaces_B1_B2");

  // surfaces_B2_B3
  std::vector<int> surfaces_B2_B3_vec;
  for (std::size_t i = 0; i < surfaces_B2_B3.size(); i++)
    surfaces_B2_B3_vec.push_back(surfaces_B2_B3[i].second);
  int surfaces_B2_B3_groupe =
      gmsh::model::addPhysicalGroup(2, surfaces_B2_B3_vec);
  gmsh::model::setPhysicalName(2, surfaces_B2_B3_groupe, "surfaces_B2_B3");

  // Surfaces contours_B1
  std::vector<int> surfaces_contours_B1_vec;
  for (std::size_t i = 0; i < surfaces_contours_B1.size(); i++)
    surfaces_contours_B1_vec.push_back(surfaces_contours_B1[i].second);
  int surfaces_contours_B1_groupe =
      gmsh::model::addPhysicalGroup(2, surfaces_contours_B1_vec);
  gmsh::model::setPhysicalName(2, surfaces_contours_B1_groupe,
                               "Surfaces du contours_B1");

  // Surfaces contours_B2
  std::vector<int> surfaces_contours_B2_vec;
  for (std::size_t i = 0; i < surfaces_contours_B2.size(); i++)
    surfaces_contours_B2_vec.push_back(surfaces_contours_B2[i].second);
  int surfaces_contours_B2_groupe =
      gmsh::model::addPhysicalGroup(2, surfaces_contours_B2_vec);
  gmsh::model::setPhysicalName(2, surfaces_contours_B2_groupe,
                               "Surfaces du contours_B2");

  // Surfaces contours_B3
  std::vector<int> surfaces_contours_B3_vec;
  for (std::size_t i = 0; i < surfaces_contours_B3.size(); i++)
    surfaces_contours_B3_vec.push_back(surfaces_contours_B3[i].second);
  int surfaces_contours_B3_groupe =
      gmsh::model::addPhysicalGroup(2, surfaces_contours_B3_vec);
  gmsh::model::setPhysicalName(2, surfaces_contours_B3_groupe,
                               "Surfaces du contours_B3");

  // -----------------------------------------------------------------------------
  gmsh::model::occ::synchronize();

  // -----------------------------------------------------------------------------
  // La taille du maillage
  // -----------------------------------------------------------------------------

  // double lcar1 = .1;
  double lcar2 = .005;

  // Assign a mesh size to all the points:
  // std::vector<std::pair<int, int> >all_points;
  // gmsh::model::getEntities(all_points, 0.);
  // gmsh::model::mesh::setSize(all_points, lcar1);

  // Un maillage plus précis est nécessaire dans les cables coaxiaux, et les
  // interfaces
  std::vector<std::pair<int, int>> zones_precises;
  std::vector<std::pair<int, int>> zone_precise;

  gmsh::model::getBoundary(surface_E_BOX1, zone_precise, false, false, true);
  for (std::size_t i = 0; i < zone_precise.size(); i++)
    zones_precises.push_back(zone_precise[i]);

  gmsh::model::getBoundary(surface_S_BOX3, zone_precise, false, false, true);
  for (std::size_t i = 0; i < zone_precise.size(); i++)
    zones_precises.push_back(zone_precise[i]);

  gmsh::model::getBoundary(surfaces_B1_B2, zone_precise, false, false, true);
  for (std::size_t i = 0; i < zone_precise.size(); i++)
    zones_precises.push_back(zone_precise[i]);

  gmsh::model::getBoundary(surfaces_B2_B3, zone_precise, false, false, true);
  for (std::size_t i = 0; i < zone_precise.size(); i++)
    zones_precises.push_back(zone_precise[i]);

  gmsh::model::mesh::setSize(zones_precises, lcar2);

  // gmsh::model::mesh::generate(2);
  gmsh::model::mesh::generate();
  // gmsh::fltk::run();
  // gmsh::write("box.msh");
  //***************************************
  // DOMAINS
  //***************************************

  // Les volumes
  Subdomain omega(nDom);

  // Les surfaces
  Subdomain gammaInf(nDom);
  Subdomain gammaDir(nDom);
  Subdomain border(nDom);
  Interface sigma(nDom);

  omega(0) = Domain(3, Box1);
  omega(1) = Domain(3, Box2);
  omega(2) = Domain(3, Box3);

  border(0) = Domain(2, surfaces_contours_B1_groupe);
  border(1) = Domain(2, surfaces_contours_B2_groupe);
  border(2) = Domain(2, surfaces_contours_B3_groupe);
  msg::info << "geometry & domains have been built" << msg::endl;
  gammaDir(0) = Domain(2, surface_E_BOX1_groupe);
  gammaInf(2) = Domain(2, surface_S_BOX3_groupe);

  sigma(0, 1) = Domain(2, surfaces_B1_B2_groupe);
  sigma(1, 0) = Domain(2, surfaces_B1_B2_groupe);
  sigma(1, 2) = Domain(2, surfaces_B2_B3_groupe);
  sigma(2, 1) = Domain(2, surfaces_B2_B3_groupe);



  //***************************************
  // Topology
  //***************************************

  std::vector<std::vector<unsigned int>> topology(nDom);
  for (unsigned int i = 0; i < unsigned(nDom); ++i) {
    if (i != 0) {
      topology[i].push_back(i - 1);
    }
    if (i != unsigned(nDom) - 1) {
      topology[i].push_back(i + 1);
    }
  }
  msg::info << "Topology has been built" << msg::endl;

  //***************************************
  // Formulation
  //***************************************

  // Create DDM formulation
  gmshddm::problem::Formulation<std::complex<double>> formulation("Maxwell",
                                                                  topology);

  // Create fields
  SubdomainField<std::complex<double>, Form::Form1> E(
      "E", omega | gammaDir | gammaInf | border | sigma,
      FunctionSpaceTypeForm1::HierarchicalHCurl, FEorder);
  SubdomainField<std::complex<double>, Form::Form1> lambda(
      "lambda", border, FunctionSpaceTypeForm1::HierarchicalHCurl, FEorder);
  InterfaceField<std::complex<double>, Form::Form1> g(
      "g", sigma, FunctionSpaceTypeForm1::HierarchicalHCurl, 0);

  // Tell to the formulation that g is field that have to be exchanged between
  // subdomains
  formulation.addInterfaceField(g);
  /*****
  *** Pade coef
  *******/
  // all what we need for pade approximations
  double angleDivisor = 2;
  int padeOrder = 4;
  msg::info << "rayon A revoir " << msg::endl;
  double rayon = 1; //<========= A voir
  const double angle = pi / angleDivisor;
  const double M = 2. * padeOrder + 1.;
  std::complex<double> exp1 =
      std::complex<double>(std::cos(-angle / 2), std::sin(-angle / 2));
  std::complex<double> expC =
      std::complex<double>(std::cos(angle / 2.), std::sin(angle / 2.));
  std::complex<double> exp3 =
      std::complex<double>(std::cos(-angle), std::sin(-angle));
  std::complex<double> C0 = expC;
  std::vector<std::complex<double>> Aj(padeOrder, 0.);
  std::vector<std::complex<double>> Bj(padeOrder, 0.);
  std::complex<double> kepsilonsquare = std::complex<double>(
      k, 0.4 * pow(k, 1. / 3.) * pow((1 / rayon), 2. / 3.));
  kepsilonsquare *= kepsilonsquare;
  for (int i = 0; i < padeOrder; i++) {
    std::complex<double> aj = std::sin((i + 1) * pi / M);
    aj = aj * aj * 2. / M;
    std::complex<double> bj = std::cos((i + 1) * pi / M);
    bj *= bj;
    std::complex<double> den = 1. + bj * (exp3 - 1.);
    Aj[i] = exp1 * aj / (den * den);
    Bj[i] = exp3 * bj / den;
    C0 += expC * aj * (exp3 - 1.) / den;
  }
  // Declare Auxiliary  fields
  std::vector<FieldInterface<std::complex<double>> *> fieldBucket;
  std::vector<std::unordered_map<unsigned int,
                                 Field<std::complex<double>, Form::Form1> *>>
      E_aux(nDom);
  std::vector<std::unordered_map<
      unsigned int, std::unordered_map<unsigned int, Field<std::complex<double>,
                                                           Form::Form1> *>>>
      phi(nDom);
  std::vector<std::unordered_map<
      unsigned int, std::unordered_map<unsigned int, Field<std::complex<double>,
                                                           Form::Form0> *>>>
      zeta(nDom);
  for (unsigned int i = 0; i < unsigned(nDom); ++i) {
    // VOLUME TERMS
    formulation(i).galerkin(curl(dof(E(i))), curl(tf(E(i))), omega(i), gauss);
    formulation(i).galerkin(-k * k * dof(E(i)), tf(E(i)), omega(i), gauss);

    // Silver Muller
    /*  formulation(i).galerkin(-im * k * n % (dof(E(i)) % n), tf(E(i)),
                              gammaInf(i), gauss);*/
    formulation(i).galerkin(-im * k * dof(E(i)), tf(E(i)), gammaInf(i), gauss);

    // Physical source of signal
    formulation(i).galerkin(2. * im * k * formulation.physicalSource(Einc),
                            tf(E(i)), gammaDir(i), gauss);
    formulation(i).galerkin(-im * k * dof(E(i)), tf(E(i)), gammaDir(i), gauss);

    // Physical source using Lagrange mutiplier
    formulation(i).galerkin(dof(lambda(i)), tf(E(i)), border(i), gauss);
    formulation(i).galerkin(dof(E(i)), tf(lambda(i)), border(i), gauss);
    formulation(i).galerkin(formulation.physicalSource(functionZero),
                            tf(lambda(i)), border(i), gauss); // not required

    // Artificial source on transmission boundaries
    for (unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      if (pade) {
        E_aux[i].insert(std::make_pair(
            j,
            new Field<std::complex<double>, Form::Form1>(
                "E_aux_" + std::to_string(i) + std::to_string(j), sigma(i, j),
                gmshfem::field::FunctionSpaceTypeForm1::HierarchicalHCurl,
                FEorder)));
        fieldBucket.push_back(E_aux[i][j]);
        std::unordered_map<unsigned int,
                           Field<std::complex<double>, Form::Form1> *>
            phi_ij;
        std::unordered_map<unsigned int,
                           Field<std::complex<double>, Form::Form0> *>
            zeta_ij;
        for (int Np = 0; Np < padeOrder; ++Np) {
          phi_ij.insert(std::make_pair(
              Np, new Field<std::complex<double>, Form::Form1>(
                      "phi_" + std::to_string(i) + std::to_string(j) +
                          std::to_string(Np),
                      sigma(i, j),
                      gmshfem::field::FunctionSpaceTypeForm1::HierarchicalHCurl,
                      0)));
          zeta_ij.insert(std::make_pair(
              Np,
              new Field<std::complex<double>, Form::Form0>(
                  "zeta_" + std::to_string(i) + std::to_string(j) +
                      std::to_string(Np),
                  sigma(i, j),
                  gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1, 1)));
          fieldBucket.push_back(phi_ij[Np]);
          fieldBucket.push_back(zeta_ij[Np]);
        }
        phi[i].insert(std::make_pair(j, phi_ij));
        zeta[i].insert(std::make_pair(j, zeta_ij));

        // Boundary conditions
        formulation(i).galerkin( -im * k * dof(*E_aux[i][j]), tf(E(i)),
                                sigma(i, j), gauss);
        // Auxiliary equations E_auxi0
        formulation(i).galerkin(C0 * dof(*E_aux[i][j]), tf(*E_aux[i][j]),
                                sigma(i, j), gauss);
        formulation(i).galerkin(-dof(E(i)), tf(*E_aux[i][j]), sigma(i, j),
                                gauss);
        formulation(i).galerkin(1. / kepsilonsquare * curl(dof(E(i))),
                                curl(tf(*E_aux[i][j])), sigma(i, j), gauss);

        for (int Np = 0; Np < padeOrder; ++Np) {
          formulation(i).galerkin(Aj[Np] * grad(dof(*zeta[i][j][Np])),
                                  tf(*E_aux[i][j]), sigma(i, j), gauss);
          formulation(i).galerkin(-Aj[Np] / kepsilonsquare *
                                      curl(dof(*phi[i][j][Np])),
                                  curl(tf(*E_aux[i][j])), sigma(i, j), gauss);

          // Auxiliary equations phi
          formulation(i).galerkin(dof(*phi[i][j][Np]), tf(*phi[i][j][Np]),
                                  sigma(i, j), gauss);
          formulation(i).galerkin(Bj[Np] * grad(dof(*zeta[i][j][Np])),
                                  tf(*phi[i][j][Np]), sigma(i, j), gauss);
          formulation(i).galerkin(-Bj[Np] / kepsilonsquare *
                                      curl(dof(*phi[i][j][Np])),
                                  curl(tf(*phi[i][j][Np])), sigma(i, j), gauss);

          formulation(i).galerkin(-dof(*E_aux[i][j]), tf(*phi[i][j][Np]),
                                  sigma(i, j), gauss);
          // Auxiliary equations zeta01
          formulation(i).galerkin(dof(*zeta[i][j][Np]), tf(*zeta[i][j][Np]),
                                  sigma(i, j), gauss);
          formulation(i).galerkin(1. / kepsilonsquare * dof(*phi[i][j][Np]),
                                  grad(tf(*zeta[i][j][Np])), sigma(i, j),
                                  gauss);
        }
      } else {
        /*  formulation(i).galerkin(-im * k * n % (dof(E(i)) % n), tf(E(i)),
                                  sigma(i, j), gauss);*/
        formulation(i).galerkin(-im * k * dof(E(i)), tf(E(i)), sigma(i, j),
                                gauss);
      }
      formulation(i).galerkin(formulation.artificialSource(g(j, i)), tf(E(i)),
                              sigma(i, j), gauss);
    }
    // INTERFACE TERMS
    for (unsigned int jj = 0; jj < topology[i].size(); ++jj) {
      const unsigned int j = topology[i][jj];
      formulation(i, j).galerkin(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
      formulation(i, j).galerkin(formulation.artificialSource(g(j, i)),
                                 tf(g(i, j)), sigma(i, j), gauss);
      if (pade) {
        formulation(i, j).galerkin(-2. * im * k * (*E_aux[i][j]), tf(g(i, j)),
                                   sigma(i, j), gauss);
      } else {
        formulation(i, j).galerkin(-2. * im * k * E(i), tf(g(i, j)),
                                   sigma(i, j), gauss);
        /*formulation(i, j).galerkin(-2. * im * k * n % (E(i) % n), tf(g(i, j)),
                                   sigma(i, j), gauss);*/
      }
    }
  }

  formulation.pre();
  formulation.solve("gmres");
  for (unsigned int i = 0; i < fieldBucket.size(); ++i) {
    delete fieldBucket[i];
  }
  // save field E
  for (int i = 0; i < int(nDom); ++i) {
    save(E(i), omega(i), "E" + std::to_string(i));
  }
  return 0;
}
