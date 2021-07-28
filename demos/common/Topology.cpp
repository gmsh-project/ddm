#include "gmsh.h"
#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshfem/Message.h>
#include <gmshfem/Domain.h>
#include <map>
#include <set>

using namespace gmshddm;
using namespace gmshddm::domain;
using namespace gmshfem::domain;

void partitionMetis(unsigned int nDom)
{
  gmsh::model::mesh::partition(nDom);
  gmsh::write("part_metis.msh");
  gmsh::model::occ::synchronize();
}

void partitionChess(int Nx, int Ny,
                    std::map<std::pair<int, int>, std::pair<int, int>> &parents,
                    std::map<std::pair<int, int>, std::vector<int>> &partitions, bool source)
{
  // create cutting subdomains
  double xmin, xmax, ymin, ymax;
  gmsh::option::getNumber("General.MinX", xmin);
  gmsh::option::getNumber("General.MaxX", xmax);
  gmsh::option::getNumber("General.MinY", ymin);
  gmsh::option::getNumber("General.MaxY", ymax);
  double dx = (xmax - xmin) / Nx;
  double dy = (ymax - ymin) / Ny;
  std::vector<std::pair<int, int> > cuts;
  for(int i = 1; i < Nx; i++) {
    int p1 = gmsh::model::occ::addPoint(xmin + i * dx, ymin, 0);
    int p2 = gmsh::model::occ::addPoint(xmin + i * dx, ymax, 0);
    int l = gmsh::model::occ::addLine(p1, p2);
    cuts.push_back(std::make_pair(1, l));
  }
  for(int i = 1; i < Ny; i++) {
    int p1 = gmsh::model::occ::addPoint(xmin, ymin + i * dy, 0);
    int p2 = gmsh::model::occ::addPoint(xmax, ymin + i * dy, 0);
    int l = gmsh::model::occ::addLine(p1, p2);
    cuts.push_back(std::make_pair(1, l));
  }
  unsigned int ncuts = cuts.size();

  // get all curves, and add them to the cutting lines
  std::vector<std::pair<int, int>> allcurv;
  gmsh::model::getEntities(allcurv, 1);
  //int nbound = allcurv.size();

  cuts.insert(cuts.end(), allcurv.begin(), allcurv.end());

  // get all surfaces
  std::vector<std::pair<int, int>> allsurf;
  gmsh::model::getEntities(allsurf, 2);
  // get all points
  std::vector<std::pair<int, int>> allpoints;
  gmsh::model::getEntities(allpoints, 0);
  //unsigned int npoints = allpoints.size();
  std::pair<int, int> pointSource;
  if (source) {
    pointSource = allpoints[0];
  }
  // record existing link between entities and physical groups
  std::map<std::pair<int, int>, std::vector<int>> groups;
  for(auto e: allcurv) {
    std::vector<int> ptags;
    gmsh::model::getPhysicalGroupsForEntity(e.first, e.second, ptags);
    if(!ptags.empty()) groups[e] = ptags;
  }
  for(auto e: allsurf) {
    std::vector<int> ptags;
    gmsh::model::getPhysicalGroupsForEntity(e.first, e.second, ptags);
    if(!ptags.empty()) groups[e] = ptags;
  }
  for(auto e: allpoints) {
    std::vector<int> ptags;
    gmsh::model::getPhysicalGroupsForEntity(e.first, e.second, ptags);
    if(!ptags.empty()) groups[e] = ptags;
  }

  // record physical names
  std::vector<std::pair<int, int>> allgroups;
  std::map<std::pair<int, int>, std::string> names;
  gmsh::model::getPhysicalGroups(allgroups);
  for(auto g: allgroups) {
    std::string name;
    gmsh::model::getPhysicalName(g.first, g.second, name);
    if(!name.empty()) names[g] = name;
  }

  // remove all physical groups (they would be destroyed by the next synchronize
  // after the fragmentation anyway)
  gmsh::model::removePhysicalGroups();

  // fragment all the surfaces with the cutting lines as well as the
  // pre-existing curves (so that we get before/after correspondances also for
  // boundary conditions, if any)
  std::vector<std::pair<int, int> > frag;
  std::vector<std::vector<std::pair<int, int> > > corr;
  gmsh::model::occ::fragment(cuts, allsurf, frag, corr);
  gmsh::model::occ::synchronize();

  // get the before/after fragmentation correspondances
  std::vector<std::pair<int, int> > in = cuts;
  in.insert(in.end(), allsurf.begin(), allsurf.end());

  // recreate the physicals with the new entities obtained after fragmentation,
  // and keep track of "parents" in a similar way than the mesh partitioner
  // would
  std::map<std::pair<int, int>, std::set<std::pair<int, int>>> newphys;
  for(std::size_t i = 0; i < in.size(); i++) {
    std::vector<int> ptags = groups[in[i]];
    for(auto p : ptags) {
      for(auto e : corr[i]) {
        newphys[std::make_pair(in[i].first, p)].insert(e);
      }
    }
    if(i >= ncuts) { // for all boundary curves and surfaces, but not the cuts
      for(auto e : corr[i]) parents[e] = in[i];
    }
  }

  if (source) { // add manually point source group and parent
    std::vector<int> ptags = groups[pointSource];
    newphys[std::make_pair(pointSource.first, ptags[0])].insert(std::make_pair(0,99));
    parents[pointSource] = std::make_pair(2,1);
  }

  for(auto g : newphys) {
    std::vector<int> ents;
    for(auto e : g.second) ents.push_back(e.second);
    gmsh::model::addPhysicalGroup(g.first.first, ents, g.first.second);
    gmsh::model::setPhysicalName(g.first.first, g.first.second,
                                 names[std::make_pair(g.first.first, g.first.second)]);
  }
  // remove all remaining bits of cutting curves that are not connected to
  // surfaces
  std::vector<std::pair<int, int>> ent;
  gmsh::model::getEntities(ent, 1);
  gmsh::model::removeEntities(ent);
  //gmsh::model::getEntities(ent, 0);
  //gmsh::model::removeEntities(ent);

  // fill parents for the remaining orphans
  gmsh::model::getEntities(ent, 1);
  std::vector<int> orph;
  for(auto e : ent) {
    if(!parents.count(e)) {
      orph.push_back(e.second);
      std::vector<int> up, down;
      gmsh::model::getAdjacencies(e.first, e.second, up, down);
      if(up.size() == 2) {
        std::pair<int, int> e0(2, up[0]);
        std::pair<int, int> e1(2, up[1]);
        if(parents.count(e0) && parents.count(e1) && parents[e0] == parents[e1]) {
          parents[e] = parents[e0];
        }
        else {
          printf("Curve %d has two different parents - should not happen",
                 e.second);
        }
      }
      else {
        printf("Curve %d connected to %ld surface(s) - should not happen",
               e.second, up.size());
      }
    }
  }

  // fill parents for the remaining orphans
  /*gmsh::model::getEntities(ent, 0);
  for(auto e : ent)  std::cout << "Entity: (" << e.first << "," << e.second << ") \n";
  std::vector<int> orph0;
  for(auto e : ent) {
    if(!parents.count(e)) {
      orph0.push_back(e.second);
      std::vector<int> up, down;
      gmsh::model::getAdjacencies(e.first, e.second, up, down);
      std::cout << "Entity: (" << e.first << "," << e.second << ") up size" << up.size() << "\n";
      for(int i=0; i < up.size(); i++) {
        std::cout << up[i] << ", ";
      }
      std::cout << "\n";
      //if (up.size() == 1) {
        std::pair<int, int> e0(2, up[0]);
        parents[e] = parents[e0];
      //}
    }
  }*/

  // create "partitions"
  std::map<std::pair<int, int>, std::set<int>> parts;
  gmsh::option::setNumber("Geometry.OCCBoundsUseStl", 1);
  double tol = 1e-6;
  int part = 1;
  for(int i = 0; i < Nx; i++) {
    for(int j = 0; j < Ny; j++) {
      double xm = xmin + i * dx;
      double ym = ymin + j * dy;
      double xM = xmin + (i + 1) * dx;
      double yM = ymin + (j + 1) * dy;
      std::vector<std::pair<int, int> > ents;
      gmsh::model::getEntitiesInBoundingBox(xm - tol, ym - tol, -tol,
                                            xM + tol, yM + tol, tol,
                                            ents, 2);
      for(auto e : ents) {
        parts[e].insert(part);
        std::vector<std::pair<int, int> > boundary;
        // curves
        gmsh::model::getBoundary({e}, boundary, false, false, false);
        for(auto b : boundary)
          parts[b].insert(part);
        // points
        gmsh::model::getBoundary({e}, boundary, false, false, true);
        for(auto b : boundary)
          parts[b].insert(part);
      }

      std::vector<std::pair<int, int> > ents0;
      gmsh::model::getEntitiesInBoundingBox(xm - tol, ym - tol, -tol, xM + tol, yM + tol, tol, ents0, 0);
      if ( (source) && (std::find(ents0.begin(), ents0.end(), std::make_pair(0,99)) != ents0.end()) ) {
        parts[ents0[0]].insert(part);
        std::cout << "Found point source in partition " << part << "\n";
        gmsh::model::mesh::embed(0,{99},2,part);
      }
      part++;
    }
  }
  for(auto p : parts)
    partitions[p.first] = std::vector<int>(p.second.begin(), p.second.end());

  gmsh::model::occ::synchronize();
  //gmsh::model::mesh::generate(2);
  gmsh::write("part_chess.msh");
}


void partitionChess3D(int Nx, int Ny, int Nz,
                    std::map<std::pair<int, int>, std::pair<int, int>> &parents,
                    std::map<std::pair<int, int>, std::vector<int>> &partitions)
{
  // double h = 0.1;
  // create cutting subdomains
  double xmin, xmax, ymin, ymax, zmin, zmax;
  gmsh::option::getNumber("General.MinX", xmin);
  gmsh::option::getNumber("General.MaxX", xmax);
  gmsh::option::getNumber("General.MinY", ymin);
  gmsh::option::getNumber("General.MaxY", ymax);
  gmsh::option::getNumber("General.MinZ", zmin);
  gmsh::option::getNumber("General.MaxZ", zmax);
  double dx = (xmax - xmin) / Nx;
  double dy = (ymax - ymin) / Ny;
  double dz = (zmax - zmin) / Nz;
  std::cout << "dx " << dx << " dy " << dy << " dz" << dz << " \n";
  std::vector<std::pair<int, int> > cuts_L;
  std::vector<std::pair<int, int> > cuts;
  for(int i = 1; i < Nx; i++) {
    std::cout << "test x, xmin: " << xmin << "xmax" << xmax << "dx" << dx << " \n";
    int p[4];
    int l[4];
    //  z
    // ^
    // |
    // |
    // (p3)*******(p2)
    //  *          *
    //  *          *
    //  *          *
    // (p0)*******(p1) --> y
    p[0] = gmsh::model::occ::addPoint(xmin + i * dx, ymin, zmin);
    p[1] = gmsh::model::occ::addPoint(xmin + i * dx, ymax, zmin);
    p[2] = gmsh::model::occ::addPoint(xmin + i * dx, ymax, zmax);
    p[3] = gmsh::model::occ::addPoint(xmin + i * dx, ymin, zmax);
    l[0] = gmsh::model::occ::addLine(p[0], p[1]);
    l[1] = gmsh::model::occ::addLine(p[1], p[2]);
    l[2] = gmsh::model::occ::addLine(p[2], p[3]);
    l[3] = gmsh::model::occ::addLine(p[3], p[0]);
    int c = gmsh::model::occ::addCurveLoop({l[0],l[1],l[2],l[3]});
    cuts_L.push_back(std::make_pair(1, c));
    int s = gmsh::model::occ::addPlaneSurface({c});
    cuts.push_back(std::make_pair(2, s));
  }
  for(int j = 1; j < Ny; j++) {
    std::cout << "test y, ymin: " << ymin << "ymax" << ymax << "dy" << dy << " \n";
    // x
    // |
    // -- > z
    int p[4];
    int l[4];
    p[0] = gmsh::model::occ::addPoint(xmin, ymin + j * dy, zmin);
    p[1] = gmsh::model::occ::addPoint(xmin, ymin + j * dy, zmax);
    p[2] = gmsh::model::occ::addPoint(xmax, ymin + j * dy, zmax);
    p[3] = gmsh::model::occ::addPoint(xmax, ymin + j * dy, zmin);
    l[0] = gmsh::model::occ::addLine(p[0], p[1]);
    l[1] = gmsh::model::occ::addLine(p[1], p[2]);
    l[2] = gmsh::model::occ::addLine(p[2], p[3]);
    l[3] = gmsh::model::occ::addLine(p[3], p[0]);
    int c = gmsh::model::occ::addCurveLoop({l[0],l[1],l[2],l[3]});
    cuts_L.push_back(std::make_pair(1, c));
    int s = gmsh::model::occ::addPlaneSurface({c});
    cuts.push_back(std::make_pair(2, s));
  }
  for(int k = 1; k < Nz; k++) {
    std::cout << "test z, zmin: " << zmin << "zmax" << zmax << "dz" << dz << " \n";
    // y
    // |
    // -- > x
    int p[4];
    int l[4];
    p[0] = gmsh::model::occ::addPoint(xmin, ymin, zmin + k * dz);
    p[1] = gmsh::model::occ::addPoint(xmax, ymin, zmin + k * dz);
    p[2] = gmsh::model::occ::addPoint(xmax, ymax, zmin + k * dz);
    p[3] = gmsh::model::occ::addPoint(xmin, ymax, zmin + k * dz);
    l[0] = gmsh::model::occ::addLine(p[0], p[1]);
    l[1] = gmsh::model::occ::addLine(p[1], p[2]);
    l[2] = gmsh::model::occ::addLine(p[2], p[3]);
    l[3] = gmsh::model::occ::addLine(p[3], p[0]);
    int c = gmsh::model::occ::addCurveLoop({l[0],l[1],l[2],l[3]});
    cuts_L.push_back(std::make_pair(1, c));
    int s = gmsh::model::occ::addPlaneSurface({c});
    cuts.push_back(std::make_pair(2, s));
  }

  unsigned int ncuts = cuts.size();
  //unsigned int ncuts_L = cuts_L.size();

  // get all curves, and add them to the cutting lines
  //std::vector<std::pair<int, int>> allcurv;
  //gmsh::model::getEntities(allcurv, 1);
  //cuts_L.insert(cuts_L.end(), allcurv.begin(), allcurv.end());
  //cuts.insert(cuts.end(), cuts_L.begin(), cuts_L.end());

  // get all surfaces, and add them to the cutting planes
  std::vector<std::pair<int, int>> allsurf;
  gmsh::model::getEntities(allsurf, 2);
  cuts.insert(cuts.end(), allsurf.begin(), allsurf.end());

  //cuts.insert(cuts.end(), allcurv.begin(), allcurv.end());
  // get all volumes
  std::vector<std::pair<int, int>> allvol;
  gmsh::model::getEntities(allvol, 3);
  //for(auto a: allcurv) {
  //  std::cout << "Curv: (" << a.first << "," << a.second << ") \n";
  //}
  for(auto a: allsurf) {
    std::cout << "Surf: (" << a.first << "," << a.second << ") \n";
  }
  for(auto a: allvol) {
    std::cout << "Vol: (" << a.first << "," << a.second << ") \n";
  }

  // record existing link between entities and physical groups
  std::map<std::pair<int, int>, std::vector<int>> groups;
  /*for(auto e: allcurv) {
    std::vector<int> ptags;
    gmsh::model::getPhysicalGroupsForEntity(e.first, e.second, ptags);
    if(!ptags.empty()) groups[e] = ptags;
  }*/
  for(auto e: allsurf) {
    std::vector<int> ptags;
    gmsh::model::getPhysicalGroupsForEntity(e.first, e.second, ptags);
    if(!ptags.empty()) groups[e] = ptags;
  }
  for(auto e: allvol) {
    std::vector<int> ptags;
    gmsh::model::getPhysicalGroupsForEntity(e.first, e.second, ptags);
    if(!ptags.empty()) groups[e] = ptags;
  }

  // record physical names
  std::vector<std::pair<int, int>> allgroups;
  std::map<std::pair<int, int>, std::string> names;
  gmsh::model::getPhysicalGroups(allgroups);
  for(auto g: allgroups) {
    std::string name;
    gmsh::model::getPhysicalName(g.first, g.second, name);
    if(!name.empty()) names[g] = name;
  }

  // remove all physical groups (they would be destroyed by the next synchronize
  // after the fragmentation anyway)
  gmsh::model::removePhysicalGroups();

  // fragment all the surfaces with the cutting lines as well as the
  // pre-existing curves (so that we get before/after correspondances also for
  // boundary conditions, if any)
  std::vector<std::pair<int, int> > frag;
  std::vector<std::vector<std::pair<int, int> > > corr;
  gmsh::model::occ::fragment(cuts, allvol, frag, corr);
  gmsh::model::occ::synchronize();

  // get the before/after fragmentation correspondances
  std::vector<std::pair<int, int> > in = cuts;
  in.insert(in.end(), allvol.begin(), allvol.end());
  for(auto a: in) {
    std::cout << "in: (" << a.first << "," << a.second << ") \n";
  }

  // recreate the physicals with the new entities obtained after fragmentation,
  // and keep track of "parents" in a similar way than the mesh partitioner
  // would
  std::map<std::pair<int, int>, std::set<std::pair<int, int>>> newphys;
  for(std::size_t i = 0; i < in.size(); i++) {
    std::vector<int> ptags = groups[in[i]];
    for(auto p : ptags) {
      for(auto e : corr[i]) {
        newphys[std::make_pair(in[i].first, p)].insert(e);
      }
    }
    if(i >= ncuts) { // for all boundary curves and surfaces, but not the cuts
      for(auto e : corr[i]) parents[e] = in[i];
    }
  }
  for(auto g : newphys) {
    std::vector<int> ents;
    for(auto e : g.second) ents.push_back(e.second);
    gmsh::model::addPhysicalGroup(g.first.first, ents, g.first.second);
    gmsh::model::setPhysicalName(g.first.first, g.first.second,
                                 names[std::make_pair(g.first.first, g.first.second)]);
  }

  // remove all remaining bits of cutting surfaces that are not connected to
  // volumes
  std::vector<std::pair<int, int>> ent;
  gmsh::model::getEntities(ent, 2);
  gmsh::model::removeEntities(ent);
  gmsh::model::getEntities(ent, 1);
  gmsh::model::removeEntities(ent);
  gmsh::model::getEntities(ent, 0);
  gmsh::model::removeEntities(ent);

  std::vector<int> orph;
  for(auto e : ent) {
    if(!parents.count(e)) {
      orph.push_back(e.second);
      std::vector<int> up, down;
      gmsh::model::getAdjacencies(e.first, e.second, up, down);
      if(up.size() == 2) {
        std::pair<int, int> e0(3, up[0]);
        std::pair<int, int> e1(3, up[1]);
        if(parents.count(e0) && parents.count(e1) && parents[e0] == parents[e1]) {
          parents[e] = parents[e0];
        }
        else {
          printf("Surface %d has two different parents - should not happen",
                 e.second);
        }
      }
      else {
        printf("Surface %d connected to %ld volume(s) - should not happen",
               e.second, up.size());
      }
    }
  }

  // fill parents for the remaining orphans
  /*gmsh::model::getEntities(ent, 1);
  std::vector<int> orph1;
  for(auto e : ent) {
    if(!parents.count(e)) {
      orph1.push_back(e.second);
      std::vector<int> up, down;
      gmsh::model::getAdjacencies(e.first, e.second, up, down);
      std::cout << "Entity: (" << e.first << "," << e.second << ") up size" << up.size() << "\n";
      for(int i=0; i < up.size(); i++) {
        std::cout << up[i] << ", ";
      }
      std::cout << "\n";
      if(up.size() == 3) {
        std::pair<int, int> e0(2, up[0]);
        std::pair<int, int> e1(2, up[1]);
        //if(parents.count(e0) && parents.count(e1) && parents[e0] == parents[e1]) {
          parents[e] = parents[e0];
        //}
        //else {
        //  printf("Curve %d has two different parents - should not happen",
          //       e.second);
        //}
      }
      //else {
      //  printf("Curve %d connected to %ld surface(s) - should not happen",
      //         e.second, up.size());
      //}
    }
  }*/

  // create "partitions"
  std::map<std::pair<int, int>, std::set<int>> parts;
  gmsh::option::setNumber("Geometry.OCCBoundsUseStl", 1);
  double tol = 1e-3;
  int part = 1;
  for(int i = 0; i < Nx; i++) {
    for(int j = 0; j < Ny; j++) {
      for(int k = 0; k < Nz; k++) {
        double xm = xmin + i * dx;
        double ym = ymin + j * dy;
        double zm = zmin + k * dz;
        double xM = xmin + (i + 1) * dx;
        double yM = ymin + (j + 1) * dy;
        double zM = zmin + (k + 1) * dz;
        std::vector<std::pair<int, int> > ents3;
        gmsh::model::getEntitiesInBoundingBox(xm - tol, ym - tol, zm - tol,
                                            xM + tol, yM + tol, zM + tol,
                                            ents3, 3);
        std::vector<std::pair<int, int> > ents2;
        gmsh::model::getEntitiesInBoundingBox(xm - tol, ym - tol, zm - tol,
                                            xM + tol, yM + tol, zM + tol,
                                            ents2, 2);

        //}
        for(auto e : ents3) {
          std::cout << "Entity part 3rd: (" << e.first << "," << e.second << ") \n";
          parts[e].insert(part);
          std::vector<std::pair<int, int> > boundary;
          // surf
          gmsh::model::getBoundary({e}, boundary, false, false, false);
          for(auto b : boundary)
            parts[b].insert(part);
          // points + curves
          gmsh::model::getBoundary({e}, boundary, false, false, true);
          for(auto b : boundary)
            parts[b].insert(part);
        }
        for(auto e : ents2) {
          std::cout << "Entity part 2nd: (" << e.first << "," << e.second << ") \n";
          /*std::vector<std::pair<int, int> > boundary;
          gmsh::model::getBoundary({e}, boundary, false, false, false);
          for(auto b : boundary)
            parts[b].insert(part);*/
        }
        //for(auto e : ents3) {
        //  parts[e].insert(part);
        //}

        part++;
      }
    }
  }
  for(auto p : parts)
    partitions[p.first] = std::vector<int>(p.second.begin(), p.second.end());

  /*for(auto p: parents) {
    std::cout << "Entity: (" << p.first.first << "," << p.first.second << "), Parent: (" << p.second.first << "," << p.second.second << ") \n";
  }
  for(auto p: partitions) {
    std::cout << "Entity: (" << p.first.first << "," << p.first.second << ") \n";
    std::vector<int> part = p.second;
    for(auto pp: part) {
      std::cout << "partitions: " << part[pp] << " , ";
    }
    std::cout << "\n";
  }*/
  gmsh::model::occ::synchronize();
  gmsh::model::mesh::generate(3);
  gmsh::model::mesh::setOrder(2);
  gmsh::write("part_chess3D.msh");
}

void GetTopology(std::vector< std::vector< unsigned int > > &topology, std::vector<gmshddm::domain::Subdomain> &omega,
  gmshddm::domain::Interface &sigma,
  std::vector<gmshddm::domain::Subdomain> &gammaBC, std::vector< std::pair<int,std::string> > tagNameBC,
  std::pair< gmshddm::domain::Interface, gmshddm::domain::Interface > &cornerInterface,
  std::map<std::pair<int, int>, std::pair<int, int>> parents, std::map<std::pair<int, int>, std::vector<int>> partitions,
  int dim)
{

  if ( partitions.empty() || parents.empty() ) { // try to fill parents and partitions if they are not specified
    std::vector<std::pair<int, int> > entities;
    gmsh::model::getEntities(entities);
    for(auto e: entities) {
      std::vector<int> part;
      int pdim, ptag;
      gmsh::model::getPartitions(e.first, e.second, part);
      if( part.size() ) {
        partitions.insert( {std::make_pair(e.first, e.second) , part});
        gmsh::model::getParent(e.first, e.second, pdim, ptag);
        parents.insert( {std::make_pair(e.first, e.second) , std::make_pair(pdim, ptag)});
      }
    }
  }

  int token=0;
  std::vector<int> iptags;
  for(auto p: partitions) {
    auto e = p.first;
    std::pair<int, int> key_parents;
    if(e.first > 0) {
      key_parents = parents.at(p.first);
    }
    std::string type;
    gmsh::model::getType(e.first, e.second, type);
    std::vector<int> part = p.second;
    bool verbose = false;
    if (verbose) {
      std::cout << " - Entity (" << e.first << "," << e.second << ") " << "of type " << type << "\n";
      std::cout << " Parent: (" << key_parents.first << "," << key_parents.second << ")\n";
      std::cout << " Partition(s):";
      for(auto pp: part ) {
        std::cout << " " << pp;
      }
      std::cout << "\n";
      std::vector<std::pair<int, int> > bnd;
      gmsh::model::getBoundary({e}, bnd);
      std::cout << " - Boundary:";
      for(auto b : bnd) {
        std::cout << " (" << b.first << "," << b.second << ")";
      }
      std::cout << "\n";
    }

    int pdim = key_parents.first;
    int ptag = key_parents.second;
    if ( e.first == dim ) {
        if ( !std::count(iptags.begin(), iptags.end(), ptag) ) iptags.push_back(ptag);
        gmsh::model::addPhysicalGroup(dim, {e.second}, e.second+10);
        gmsh::model::setPhysicalName(dim, e.second+10, "omega_" + std::to_string(part[0]-1) + "dom_" + std::to_string(ptag));
        std::cout << "Set up omega_i, i=" << (part[0]-1) << "\n";
        omega[iptags.size()-1](part[0]-1) |= Domain(dim,e.second+10);
    }

    if ( (pdim == dim) && (e.first == (dim-1)) ) {
        gmsh::model::addPhysicalGroup(dim-1, {e.second}, e.second+1000);
        gmsh::model::setPhysicalName(dim-1, e.second+1000, "sigma_" + std::to_string(part[0]-1) + "_" + std::to_string(part[1]-1) + "dom_" + std::to_string(ptag));
        std::cout << "Set up sigma_ij, i=" << (part[0]-1) << ", j=" << (part[1]-1) << "\n";
        sigma(part[0]-1,part[1]-1) |= Domain(dim-1,e.second+1000);
        sigma(part[1]-1,part[0]-1) |= Domain(dim-1,e.second+1000);

        if (dim == 2) {
          std::vector<int> up,down;
          gmsh::model::getAdjacencies(e.first, e.second, up, down); // get the curves adjacents to each corner point
          for(unsigned int j=0; j < down.size(); j++) {
            std::cout << "found adjacency to interface of tag " << down[j] << "\n";
          }

          gmsh::model::addPhysicalGroup(dim-2, {down[0]}, 1000+token);
          std::vector<int> VectPartitionsCorner0 = partitions.at(std::make_pair(0,down[0]));
          std::cout << "Nb of shared partitions first: " << VectPartitionsCorner0.size() << "\n";
          gmsh::model::setPhysicalName(dim-2, 1000+token, "Corner_" + std::to_string(part[0]-1) + std::to_string(part[1]-1) + "_" + std::to_string(down[0]) );
          cornerInterface.first(part[0]-1, part[1]-1) = Domain(dim-2, 1000+token);
          cornerInterface.first(part[1]-1, part[0]-1) = Domain(dim-2, 1000+token);
          token++;

          gmsh::model::addPhysicalGroup(dim-2, {down[1]}, 1000+token);
          std::vector<int> VectPartitionsCorner1 = partitions.at(std::make_pair(0,down[1]));
          std::cout << "Nb of shared partitions second: " << VectPartitionsCorner1.size() << "\n";
          gmsh::model::setPhysicalName(dim-2, 1000+token, "Corner_" + std::to_string(part[0]-1) + std::to_string(part[1]-1) + "_" + std::to_string(down[1]) );
          cornerInterface.second(part[0]-1, part[1]-1) = Domain(0, 1000+token);
          cornerInterface.second(part[1]-1, part[0]-1) = Domain(0, 1000+token);
          token++;
        }

        topology[part[0]-1].push_back(part[1]-1);
        topology[part[1]-1].push_back(part[0]-1);
    }

    for(unsigned t = 0; t < tagNameBC.size(); t++) {
      if ( (e.first == (dim-1)) && (pdim == (dim-1)) && ( ptag == tagNameBC[t].first ) ) {
        std::cout << "Set up boundary of tag " << tagNameBC[t].first << " and name " << tagNameBC[t].second << "\n";
        gmsh::model::addPhysicalGroup(dim-1, {e.second}, e.second+2000);
        gmsh::model::setPhysicalName(dim-1, e.second+2000, tagNameBC[t].second + "_" + std::to_string(part[0]-1) );
        gammaBC[t](part[0]-1) |= Domain(dim-1, e.second+2000);
      }
      if ( (e.first == (dim-2)) && (part.size()==1) && ( e.second == tagNameBC[t].first ) ) {
        std::cout << "Set up point source of tag " << tagNameBC[t].first << " and name " << tagNameBC[t].second << "\n";
        gmsh::model::addPhysicalGroup(dim-2, {e.second}, e.second);
        gmsh::model::setPhysicalName(dim-2, e.second, tagNameBC[t].second + "_" + std::to_string(part[0]-1) );
        gammaBC[t](part[0]-1) |= Domain(dim-2, e.second);
      }
    }

  }
}
