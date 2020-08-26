// -----------------------------------------------------------------------------
//
//  Gmsh C++ Box
//
//  Box
//
// -----------------------------------------------------------------------------

#include "gmsh.h"
#include <chrono>
#include <gmshddm/Formulation.h>
#include <gmshddm/GmshDdm.h>
#include <gmshfem/Message.h>
#include <iostream>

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
  auto start = std::chrono::system_clock::now();
  GmshDdm gmshDdm(argc, argv);
  int nDom = 5;
  //***************************************
  // Données d'entrée
  //***************************************
  double pi = 3.14159265359;
  int FEorder = 0;
  gmshDdm.userDefinedParameter(FEorder, "FEorder");
  double k = 10;
  std::string gauss = "Gauss8";
  gmshDdm.userDefinedParameter(gauss, "gauss");
  gmshDdm.userDefinedParameter(k, "k");
  bool pade = true;
  gmshDdm.userDefinedParameter(pade, "pade");
  std::complex<double> im(0., 1.);
  // Vecteur normal n
  VectorFunction<std::complex<double>> n = normal<std::complex<double>>();
  // Fonction nul
  VectorFunction<std::complex<double>> functionZero =
      vector<std::complex<double>>(0., 0., 0.);

  // Onde dans le cable
  double xc, y1, y2, yc;
  xc = -20.35993764347675e-3;
  y1 = 19.26443680997603e-3;
  y2 = 20.2644362018973e-3;
  yc = (y1 + y2) / 2.;
  VectorFunction<std::complex<double>> Einc =
      vector<std::complex<double>>((x<std::complex<double>>() - xc) /
                                       (pow(y<std::complex<double>>() - yc, 2) +
                                        pow(x<std::complex<double>>() - xc, 2)),
                                   (y<std::complex<double>>() - yc) /
                                       (pow(y<std::complex<double>>() - yc, 2) +
                                        pow(x<std::complex<double>>() - xc, 2)),
                                   0.);

  msg::info << "data has been download" << msg::endl;

  // geometry and subdomains

  gmsh::model::add("geometry");

  // -----------------------------------------------------------------------------
  // Construction géométrique des objects
  // -----------------------------------------------------------------------------

  // Box 1
  int B1 = gmsh::model::occ::addBox(-40e-3, -40e-3, 0, 80e-3, 80e-3, 10e-3);

  // Box 2
  int B2 = gmsh::model::occ::addBox(-40e-3, -40e-3, 10e-3, 80e-3, 80e-3, 10e-3);

  // Box 3 :3
  int B3 = gmsh::model::occ::addBox(-40e-3, -40e-3, 20e-3, 80e-3, 80e-3, 10e-3);

  // Coaxial 1
  double r, rint, yint1, yint2;

  xc = -20.35993764347675e-3;
  y1 = 19.26443680997603e-3;
  y2 = 20.2644362018973e-3;
  yc = (y1 + y2) / 2.;
  yint1 = 19.26443680997603e-3;
  yint2 = 20.2644362018973e-3;
  r = (y2 - y1) / 2.;
  rint = (yint2 - yint1) / 2;
  int cylindre_int1 = gmsh::model::occ::addCylinder(xc, yc, 0, 0, 0, -10e-3, r);

  int cylindre_Box1_Coax =
      gmsh::model::occ::addCylinder(xc, yc, 0, 0, 0, 4.9e-3, r);

  y1 = 18.26443699396501e-3;
  y2 = 21.26443650593666e-3;
  r = (y2 - y1) / 2.;
  int cylindre_ext1 = gmsh::model::occ::addCylinder(xc, yc, 0, 0, 0, -10e-3, r);
  std::vector<std::pair<int, int>> coax1;
  std::vector<std::vector<std::pair<int, int>>> parent_children_coax1;
  gmsh::model::occ::cut({{3, cylindre_ext1}}, {{3, cylindre_int1}}, coax1,
                        parent_children_coax1);

  // Coaxial 2
  xc = 24.03341005726799e-3;
  y1 = -25.8322683627277e-3;
  y2 = -24.83226874320513e-3;
  yc = (y1 + y2) / 2.;
  r = (y2 - y1) / 2.;
  int cylindre_int2 =
      gmsh::model::occ::addCylinder(xc, yc, 30e-3, 0, 0, 10e-3, r);

  int cylindre_Box3_Coax =
      gmsh::model::occ::addCylinder(xc, yc, 30e-3, 0, 0, -4.9e-3, r);

  y1 = -26.8322682950441e-3;
  y2 = -23.83226855296643e-3;
  r = (y2 - y1) / 2.;
  int cylindre_ext2 =
      gmsh::model::occ::addCylinder(xc, yc, 30e-3, 0, 0, 10e-3, r);
  std::vector<std::pair<int, int>> coax2;
  std::vector<std::vector<std::pair<int, int>>> parent_children_coax2;
  gmsh::model::occ::cut({{3, cylindre_ext2}}, {{3, cylindre_int2}}, coax2,
                        parent_children_coax2);

  // -----------------------------------------------------------------------------
  // Construction géométrique des liaisons
  // -----------------------------------------------------------------------------

  // -----------------------------------------------------------------------------
  // Construction géométrique des liaisons
  // -----------------------------------------------------------------------------

  // Couche 2:  interfaces entre 2 matériaux diélectriques
  xc = 19.94912162780938e-3;
  y1 = 15.47450485293299e-3;
  y2 = 21.47450470643843e-3;
  yc = (y1 + y2) / 2.;
  r = (y2 - y1) / 2.;
  int disk_couche1 = gmsh::model::occ::addDisk(xc, yc, 20e-3, r, r);

  int cylindre_Box1_Box2 =
      gmsh::model::occ::addCylinder(xc, yc, 15.1e-3, 0, 0, 9.8e-3, rint);

  // Couche 1:  interfaces entre 2 matériaux diélectriques
  xc = 11.73779825731265e-3;
  y1 = -17.74717548621301e-3;
  y2 = -11.74717588853356e-3;
  yc = (y1 + y2) / 2.;
  r = (y2 - y1) / 2.;
  int disk_couche2 = gmsh::model::occ::addDisk(xc, yc, 10e-3, r, r);

  int cylindre_Box2_Box3 =
      gmsh::model::occ::addCylinder(xc, yc, 5.1e-3, 0, 0, 9.8e-3, rint);

  // -----------------------------------------------------------------------------
  // Liaisons entre les cylindres intèrieures
  // -----------------------------------------------------------------------------

  // Construction des liaisons au sein des volumes : Calcule vectoriel, dans la
  // BOX 1
  double xc1, yc1, xc2, yc2, z, Norm;

  std::vector<double> v;
  std::vector<double> u;
  xc1 = 11.73779825731265e-3;
  yc1 = (-17.74717548621301e-3 - 11.74717588853356e-3) / 2;
  xc2 = -20.35993764347675e-3;
  yc2 = (19.26443680997603e-3 + 20.26443680997603e-3) / 2;
  z = 0.5 * 10e-3;
  rint = (20.2644362018973e-3 - 19.26443680997603e-3) / 2;

  v = {xc2 - xc1, yc2 - yc1};
  Norm = sqrt(pow(yc1 - yc2, 2) + pow(xc2 - xc1, 2));
  u = {(yc1 - yc2) / Norm, (xc2 - xc1) / Norm};

  // Rectangle 1
  int rectangle1 = gmsh::model::occ::addBox(
      xc1 + rint * u[0], yc1 + rint * u[1], z - 0.1e-3, 2 * rint, Norm, 0.2e-3);
  gmsh::model::occ::rotate({{3, rectangle1}}, xc1, yc1, z, 0, 0, 1,
                           pi - acos(u[0]));

  // Construction des liaisons au sein des volumes : Calcule vectoriel, dans la
  // BOX 2
  xc1 = 19.94912162780938e-3;
  yc1 = (15.47450485293299e-3 + 21.47450470643843e-3) / 2;
  xc2 = 11.73779825731265e-3;
  yc2 = (-17.74717548621301e-3 - 11.74717588853356e-3) / 2;
  z = 1.5 * 10e-3;

  v = {xc2 - xc1, yc2 - yc1};
  Norm = sqrt(pow(yc1 - yc2, 2) + pow(xc2 - xc1, 2));
  u = {(yc1 - yc2) / Norm, (xc2 - xc1) / Norm};

  // Rectangle 2
  int rectangle2 = gmsh::model::occ::addBox(
      xc1 - rint * u[0], yc1 - rint * u[1], z - 0.1e-3, 2 * rint, Norm, 0.2e-3);
  gmsh::model::occ::rotate({{3, rectangle2}}, xc1, yc1, z, 0, 0, 1,
                           pi - acos(u[0]));

  // Construction des liaisons au sein des volumes : Calcule vectoriel, dans la
  // BOX 3
  xc1 = 19.94912162780938e-3;
  yc1 = (15.47450485293299e-3 + 21.47450470643843e-3) / 2;
  xc2 = 24.03341005726799e-3;
  yc2 = (-25.8322683627277e-3 - 24.83226874320513e-3) / 2;
  z = 2.5 * 10e-3;

  v = {xc2 - xc1, yc2 - yc1};
  Norm = sqrt(pow(yc1 - yc2, 2) + pow(xc2 - xc1, 2));
  u = {(yc1 - yc2) / Norm, (xc2 - xc1) / Norm};

  // Rectangle 3
  int rectangle3 = gmsh::model::occ::addBox(
      xc1 - rint * u[0], yc1 - rint * u[1], z - 0.1e-3, 2 * rint, Norm, 0.2e-3);
  gmsh::model::occ::rotate({{3, rectangle3}}, xc1, yc1, z, 0, 0, 1,
                           pi + acos(u[0]));

  gmsh::model::occ::synchronize();

  // Fragmentation de tous les objects, ceci permet de définir les surfaces
  // adéquates de l'object
  std::vector<std::pair<int, int>> holes;
  std::vector<std::pair<int, int>> volumes;
  holes = {{3, cylindre_Box2_Box3}, {3, rectangle1},
           {3, rectangle2},         {3, rectangle3},
           {3, cylindre_Box1_Box2}, {3, cylindre_Box3_Coax},
           {3, cylindre_Box1_Coax}};
  volumes = {{3, B1}, {3, B2}, {3, B3}, coax1[0], coax2[0]};
  std::vector<std::pair<int, int>> ov;
  std::vector<std::vector<std::pair<int, int>>> ovv;
  gmsh::model::occ::fragment(volumes, holes, ov, ovv);
  gmsh::model::occ::synchronize();

  /*gmsh::logger::write("volumes");
  for(std::size_t i = 0; i < volumes.size(); i++)
    gmsh::logger::write("(" + std::to_string(volumes[i].first) + "," +
                        std::to_string(volumes[i].second) + ")");

  gmsh::logger::write("holes");
  for(std::size_t i = 0; i < holes.size(); i++)
    gmsh::logger::write("(" + std::to_string(holes[i].first) + "," +
                        std::to_string(holes[i].second) + ")");


  gmsh::logger::write("fragment produced volumes:");
  for(std::size_t i = 0; i < ov.size(); i++)
    gmsh::logger::write("(" + std::to_string(ov[i].first) + "," +
                        std::to_string(ov[i].second) + ")");

  // ovv contains the parent-child relationships for all the input entities:
  gmsh::logger::write("before/after volume relations:");
  std::vector<std::pair<int, int> > in(1, std::pair<int, int>(3, 3));
  in.insert(in.end(), holes.begin(), holes.end());
  for(std::size_t i = 0; i < in.size(); i++) {
    std::string s = "parent (" + std::to_string(in[i].first) + "," +
                    std::to_string(in[i].second) + ") -> child";
    for(std::size_t j = 0; j < ovv[i].size(); j++) {
      s += " (" + std::to_string(ovv[i][j].first) + "," +
           std::to_string(ovv[i][j].second) + ")";
    }
    gmsh::logger::write(s);
  }
  */

  // Réidentification des volumes après fragment
  B1 = ovv[0][0].second;
  B2 = ovv[1][0].second;
  B3 = ovv[2][0].second;
  coax1[0] = ovv[3][0];
  coax2[0] = ovv[4][0];

  // Création des interfaces entre volumes
  holes = {{3, B1}, {3, B2}, {3, B3}, coax1[0], coax2[0]};
  std::vector<std::pair<int, int>> surfaces;
  surfaces = {{2, disk_couche2}, {2, disk_couche1}};
  gmsh::model::occ::fragment(surfaces, holes, ov, ovv);
  gmsh::model::occ::synchronize();

  /*
  gmsh::logger::write("surfaces");
  for(std::size_t i = 0; i < surfaces.size(); i++)
    gmsh::logger::write("(" + std::to_string(surfaces[i].first) + "," +
                        std::to_string(surfaces[i].second) + ")");

  gmsh::logger::write("holes");
  for(std::size_t i = 0; i < holes.size(); i++)
    gmsh::logger::write("(" + std::to_string(holes[i].first) + "," +
                        std::to_string(holes[i].second) + ")");

  gmsh::logger::write("fragment produced volumes and surfaces:");
  for(std::size_t i = 0; i < ov.size(); i++)
    gmsh::logger::write("(" + std::to_string(ov[i].first) + "," +
                        std::to_string(ov[i].second) + ")");

  // ovv contains the parent-child relationships for all the input entities:
  gmsh::logger::write("before/after volume relations:");
  std::vector<std::pair<int, int> > in(1, std::pair<int, int>(3, 3));
  in.insert(in.end(), holes.begin(), holes.end());
  for(std::size_t i = 0; i < in.size(); i++) {
    std::string s = "parent (" + std::to_string(in[i].first) + "," +
                    std::to_string(in[i].second) + ") -> child";
    for(std::size_t j = 0; j < ovv[i].size(); j++) {
      s += " (" + std::to_string(ovv[i][j].first) + "," +
           std::to_string(ovv[i][j].second) + ")";
    }
    gmsh::logger::write(s);
  }
  */
  // Réidentification des surfaces après fragment
  disk_couche2 = ovv[1][0].second;
  disk_couche1 = ovv[0][0].second;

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

  // Coaxial 1
  int coaxial1 =
      gmsh::model::addPhysicalGroup(coax1[0].first, {coax1[0].second});
  gmsh::model::setPhysicalName(3, coaxial1, "cable coaxial d'entrée");

  // Coaxial 2
  int coaxial2 =
      gmsh::model::addPhysicalGroup(coax2[0].first, {coax2[0].second});
  gmsh::model::setPhysicalName(3, coaxial2, "cable coaxial de sortie");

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

  // Frontères du coaxial 1
  std::vector<std::pair<int, int>> SurfacesCoax1;
  gmsh::model::getBoundary({{3, coax1[0].second}}, SurfacesCoax1);

  // Frontères du coaxial 2
  std::vector<std::pair<int, int>> SurfacesCoax2;
  gmsh::model::getBoundary({{3, coax2[0].second}}, SurfacesCoax2);

  // All surfaces
  std::vector<std::pair<int, int>> all_surfaces;
  gmsh::model::getEntities(all_surfaces, 2);

  // Frontière d'entrée dans le cable coaxial 1
  std::vector<std::pair<int, int>> Surface_entree;
  gmsh::model::getEntitiesInBoundingBox(-40e-3, -40e-3, -11e-3, 40e-3, 40e-3,
                                        -9e-3, Surface_entree, 2);

  /*
  gmsh::logger::write("surfaces");
  for(std::size_t i = 0; i < surfacees.size(); i++)
    gmsh::logger::write("(" + std::to_string(surfacees[i].first) + "," +
                        std::to_string(surfacees[i].second) + ")");
  */

  // Frontière de sortie dans le cable coaxial 2
  std::vector<std::pair<int, int>> Surface_sortie;
  gmsh::model::getEntitiesInBoundingBox(-40e-3, -40e-3, 39e-3, 40e-3, 40e-3,
                                        41e-3, Surface_sortie, 2);

  // -----------------------------------------------------------------------------
  // Séparation des frontières : surfaces_contours, surface_E_BOX1,
  // surface_S_BOX3, surfaces_B1_B2, surfaces_B2_B3, surface_contours_B1,
  // surface_contours_B2 surface_contours_B3, surface_contours_coax1,
  // surface_contours_coax2
  // -----------------------------------------------------------------------------

  // surface_E_BOX1
  std::vector<std::pair<int, int>> surface_E_BOX1;
  std::sort(SurfacesBox1.begin(), SurfacesBox1.end());
  std::sort(SurfacesCoax1.begin(), SurfacesCoax1.end());
  std::set_intersection(SurfacesBox1.begin(), SurfacesBox1.end(),
                        SurfacesCoax1.begin(), SurfacesCoax1.end(),
                        std::back_inserter(surface_E_BOX1));

  // surface_S_BOX3
  std::vector<std::pair<int, int>> surface_S_BOX3;
  std::sort(SurfacesBox3.begin(), SurfacesBox3.end());
  std::sort(SurfacesCoax2.begin(), SurfacesCoax2.end());
  std::set_intersection(SurfacesBox3.begin(), SurfacesBox3.end(),
                        SurfacesCoax2.begin(), SurfacesCoax2.end(),
                        std::back_inserter(surface_S_BOX3));

  // surfaces_B1_B2
  std::vector<std::pair<int, int>> surfaces_B1_B2;
  surfaces_B1_B2.push_back({2, disk_couche1});

  // surfaces_B2_B3
  std::vector<std::pair<int, int>> surfaces_B2_B3;
  surfaces_B2_B3.push_back({2, disk_couche2});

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
  surfaces_less.insert(surfaces_less.end(), Surface_entree.begin(),
                       Surface_entree.end());
  surfaces_less.insert(surfaces_less.end(), Surface_sortie.begin(),
                       Surface_sortie.end());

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

  // surface_contours_coax1
  std::vector<std::pair<int, int>> surface_contours_coax1;
  std::sort(SurfacesCoax1.begin(), SurfacesCoax1.end());
  std::sort(surfaces_contours.begin(), surfaces_contours.end());
  std::set_intersection(SurfacesCoax1.begin(), SurfacesCoax1.end(),
                        surfaces_contours.begin(), surfaces_contours.end(),
                        std::back_inserter(surface_contours_coax1));

  // surface_contours_coax2
  std::vector<std::pair<int, int>> surface_contours_coax2;
  std::sort(SurfacesCoax2.begin(), SurfacesCoax2.end());
  std::sort(surfaces_contours.begin(), surfaces_contours.end());
  std::set_intersection(SurfacesCoax2.begin(), SurfacesCoax2.end(),
                        surfaces_contours.begin(), surfaces_contours.end(),
                        std::back_inserter(surface_contours_coax2));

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

  // surface_contours_coax1
  std::vector<int> surface_contours_coax1_vec;
  for (std::size_t i = 0; i < surface_contours_coax1.size(); i++)
    surface_contours_coax1_vec.push_back(surface_contours_coax1[i].second);
  int surface_contours_coax1_groupe =
      gmsh::model::addPhysicalGroup(2, surface_contours_coax1_vec);
  gmsh::model::setPhysicalName(2, surface_contours_coax1_groupe,
                               "Surfaces du contours_coax1");

  // surface_contours_coax2
  std::vector<int> surface_contours_coax2_vec;
  for (std::size_t i = 0; i < surface_contours_coax2.size(); i++)
    surface_contours_coax2_vec.push_back(surface_contours_coax2[i].second);
  int surface_contours_coax2_groupe =
      gmsh::model::addPhysicalGroup(2, surface_contours_coax2_vec);
  gmsh::model::setPhysicalName(2, surface_contours_coax2_groupe,
                               "Surfaces du contours_coax2");

  // Surface_entree
  std::vector<int> Surface_entree_vec;
  for (std::size_t i = 0; i < Surface_entree.size(); i++)
    Surface_entree_vec.push_back(Surface_entree[i].second);
  int Surface_entree_groupe =
      gmsh::model::addPhysicalGroup(2, Surface_entree_vec);
  gmsh::model::setPhysicalName(2, Surface_entree_groupe,
                               "Surfaces entrée du signal");

  // Surface_sortie
  std::vector<int> Surface_sortie_vec;
  for (std::size_t i = 0; i < Surface_sortie.size(); i++)
    Surface_sortie_vec.push_back(Surface_sortie[i].second);
  int Surface_sortie_groupe =
      gmsh::model::addPhysicalGroup(2, Surface_sortie_vec);
  gmsh::model::setPhysicalName(2, Surface_sortie_groupe,
                               "Surfaces sortie du signal");

  // -----------------------------------------------------------------------------
  gmsh::model::occ::synchronize();

  // -----------------------------------------------------------------------------
  // La taille du maillage
  // -----------------------------------------------------------------------------

  double lcar1 = 5e-3;
  double lcar2 = 0.2e-3;

  // Assign a mesh size to all the points:
  std::vector<std::pair<int, int>> all_points;
  gmsh::model::getEntities(all_points, 0.);
  gmsh::model::mesh::setSize(all_points, lcar1);

  // Un maillage plus précis est nécessaire dans les cables coaxiaux, et les
  // interfaces
  std::vector<std::pair<int, int>> zones_precises;
  std::vector<std::pair<int, int>> zone_precise;

  gmsh::model::getBoundary(SurfacesCoax1, zone_precise, false, false, true);
  for (std::size_t i = 0; i < zone_precise.size(); i++)
    zones_precises.push_back(zone_precise[i]);

  gmsh::model::getBoundary(SurfacesCoax2, zone_precise, false, false, true);
  for (std::size_t i = 0; i < zone_precise.size(); i++)
    zones_precises.push_back(zone_precise[i]);

  gmsh::model::getBoundary(surfaces_B1_B2, zone_precise, false, false, true);
  for (std::size_t i = 0; i < zone_precise.size(); i++)
    zones_precises.push_back(zone_precise[i]);

  gmsh::model::getBoundary(surfaces_B2_B3, zone_precise, false, false, true);
  for (std::size_t i = 0; i < zone_precise.size(); i++)
    zones_precises.push_back(zone_precise[i]);

  gmsh::model::mesh::setSize(zones_precises, lcar2);

  gmsh::model::mesh::generate();
  // gmsh::fltk::run();

  //***************************************
  // SUBDOMAINS
  //***************************************

  // Les volumes
  Subdomain omega(nDom);

  // Les surfaces
  Subdomain gammaInf(nDom);
  Subdomain gammaDir(nDom);
  Subdomain border(nDom);
  Interface sigma(nDom);

  omega(0) = Domain(3, coaxial1);
  omega(1) = Domain(3, Box1);
  omega(2) = Domain(3, Box2);
  omega(3) = Domain(3, Box3);
  omega(4) = Domain(3, coaxial2);

  border(0) = Domain(2, surface_contours_coax1_groupe);
  border(1) = Domain(2, surfaces_contours_B1_groupe);
  border(2) = Domain(2, surfaces_contours_B2_groupe);
  border(3) = Domain(2, surfaces_contours_B3_groupe);
  border(4) = Domain(2, surface_contours_coax2_groupe);

  gammaDir(0) = Domain(2, Surface_entree_groupe);
  gammaInf(4) = Domain(2, Surface_sortie_groupe);

  sigma(0, 1) = Domain(2, surface_E_BOX1_groupe);
  sigma(1, 0) = Domain(2, surface_E_BOX1_groupe);

  sigma(1, 2) = Domain(2, surfaces_B1_B2_groupe);
  sigma(2, 1) = Domain(2, surfaces_B1_B2_groupe);
  sigma(2, 3) = Domain(2, surfaces_B2_B3_groupe);
  sigma(3, 2) = Domain(2, surfaces_B2_B3_groupe);

  sigma(3, 4) = Domain(2, surface_S_BOX3_groupe);
  sigma(4, 3) = Domain(2, surface_S_BOX3_groupe);

  gmsh::write("box.msh");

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
  Field<std::complex<double>, Form::Form1> *E_aux[nDom][nDom];
  Field<std::complex<double>, Form::Form1> *phi[nDom][nDom][padeOrder];
  Field<std::complex<double>, Form::Form0> *zeta[nDom][nDom][padeOrder];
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
        E_aux[i][j] = new Field<std::complex<double>, Form::Form1>(
            "E_aux_" + std::to_string(i) + std::to_string(j), sigma(i, j),
            gmshfem::field::FunctionSpaceTypeForm1::HierarchicalHCurl, FEorder);
        fieldBucket.push_back(E_aux[i][j]);

        for (int Np = 0; Np < padeOrder; ++Np) {
          phi[i][j][Np] = new Field<std::complex<double>, Form::Form1>(
              "phi_" + std::to_string(i) + std::to_string(j) +
                  std::to_string(Np),
              sigma(i, j),
              gmshfem::field::FunctionSpaceTypeForm1::HierarchicalHCurl, 0);
          zeta[i][j][Np] = new Field<std::complex<double>, Form::Form0>(
              "zeta_" + std::to_string(i) + std::to_string(j) +
                  std::to_string(Np),
              sigma(i, j),
              gmshfem::field::FunctionSpaceTypeForm0::HierarchicalH1, 1);
          fieldBucket.push_back(zeta[i][j][Np]);
          fieldBucket.push_back(zeta[i][j][Np]);
        }
        // Boundary conditions
        formulation(i).galerkin(im * k * dof(*E_aux[i][j]), tf(E(i)),
                                sigma(i, j), gauss);
        // Auxiliary equations E_auxi0
        formulation(i).galerkin(C0 * dof(*E_aux[i][j]), tf(*E_aux[i][j]),
                                sigma(i, j), gauss);
        formulation(i).galerkin(dof(E(i)), tf(*E_aux[i][j]), sigma(i, j),
                                gauss);
        formulation(i).galerkin(-1. / kepsilonsquare * curl(dof(E(i))),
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
  auto end = std::chrono::system_clock::now();
  auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(end - start);
  std::cout << elapsed.count() << '\n';
  // msg::info << "Le temps de calcul est de " << elapsed << msg::endl;
  return 0;
}
