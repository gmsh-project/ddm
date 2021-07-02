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
                    std::map<std::pair<int, int>, std::vector<int>> &partitions)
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
  gmsh::model::getEntities(ent, 0);
  gmsh::model::removeEntities(ent);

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
      part++;
    }
  }
  for(auto p : parts)
    partitions[p.first] = std::vector<int>(p.second.begin(), p.second.end());

  gmsh::model::mesh::generate(2);
  gmsh::write("part_chess.msh");
}

void GetTopology(std::vector< std::vector< unsigned int > > &topology, gmshddm::domain::Subdomain &omega,
  gmshddm::domain::Interface &sigma, std::vector<gmshddm::domain::Subdomain> &gammaBC, std::vector< std::pair<int,std::string> > tagNameBC,
  std::map<std::pair<int, int>, std::pair<int, int>> parents, std::map<std::pair<int, int>, std::vector<int>> partitions, int dim=2)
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

  for(auto p: partitions) { // loop over the partitions to push the topology
    auto e = p.first;
    std::pair<int, int> key_parents;
    if(e.first > 0) {
      key_parents = parents.at(p.first);
    }
    std::string type;
    gmsh::model::getType(e.first, e.second, type);
    std::cout << " - Entity (" << e.first << "," << e.second << ") " << "of type " << type << "\n";
    std::cout << " Parent: (" << key_parents.first << "," << key_parents.second << ")\n";
    std::cout << " Partition(s):";
    std::vector<int> part = p.second;
    for(auto pp: part ) {
      std::cout << " " << pp;
    }
    std::cout << "\n";

    int pdim = key_parents.first;
    int ptag = key_parents.second;
    if ( e.first == dim ) { // identify volumes
        gmsh::model::addPhysicalGroup(dim, {e.second}, e.second);
        gmsh::model::setPhysicalName(dim, e.second, "omega_" + std::to_string(part[0]-1) );
        std::cout << "Set up omega_i, i=" << (part[0]-1) << "\n";
        omega(part[0]-1) |= Domain(dim,e.second);
    }

    if ( (pdim == dim) && (e.first == (dim-1)) ) { // identify interfaces
        gmsh::model::addPhysicalGroup(dim-1, {e.second}, e.second);
        gmsh::model::setPhysicalName(dim-1, e.second, "sigma_" + std::to_string(part[0]-1) + "_" + std::to_string(part[1]-1) );
        std::cout << "Set up sigma_ij, i=" << (part[0]-1) << ", j=" << (part[1]-1) << "\n";
        sigma(part[0]-1,part[1]-1) |= Domain(dim-1,e.second);
        sigma(part[1]-1,part[0]-1) |= Domain(dim-1,e.second);
        topology[part[0]-1].push_back(part[1]-1);
        topology[part[1]-1].push_back(part[0]-1);
    }

    for(unsigned t = 0; t < tagNameBC.size(); t++) { // identify split boundary conditions
      if ( (e.first == (dim-1)) && (pdim == (dim-1)) && ( ptag == tagNameBC[t].first ) ) {
        std::cout << "Set up boundary of tag " << tagNameBC[t].first << " and name " << tagNameBC[t].second << "\n";
        gmsh::model::addPhysicalGroup(dim-1, {e.second}, e.second);
        gmsh::model::setPhysicalName(dim-1, e.second, tagNameBC[t].second + "_" + std::to_string(part[0]-1) );
        gammaBC[t](part[0]-1) |= Domain(dim-1, e.second);
      }
    }

  }
}

void GetTopologyPml(std::vector< std::vector< unsigned int > > &topology, gmshddm::domain::Subdomain &omegaPhy,
  gmshddm::domain::Subdomain &omegaPml, gmshddm::domain::Interface &sigmaPhy, gmshddm::domain::Interface &sigmaPml,
  std::vector<gmshddm::domain::Subdomain> &gammaBC, std::vector< std::pair<int,std::string> > tagNameBC,
  std::map<std::pair<int, int>, std::pair<int, int>> parents, std::map<std::pair<int, int>, std::vector<int>> partitions, int dim)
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

  for(auto p: partitions) {
    auto e = p.first;
    std::pair<int, int> key_parents;
    if(e.first > 0) {
      key_parents = parents.at(p.first);
    }
    std::string type;
    gmsh::model::getType(e.first, e.second, type);
    std::cout << " - Entity (" << e.first << "," << e.second << ") " << "of type " << type << "\n";
    std::cout << " Parent: (" << key_parents.first << "," << key_parents.second << ")\n";
    std::cout << " Partition(s):";
    std::vector<int> part = p.second;
    for(auto pp: part ) {
      std::cout << " " << pp;
    }
    std::cout << "\n";

    int pdim = key_parents.first;
    int ptag = key_parents.second;
    if ( e.first == dim ) {
      if (ptag == 1) { // gmsh tag of physical volume/surface - TODO unify with GetTopology
        gmsh::model::addPhysicalGroup(dim, {e.second}, e.second);
        gmsh::model::setPhysicalName(dim, e.second, "omegaPhy_" + std::to_string(part[0]-1) );
        std::cout << "Set up omega_i phy, i=" << (part[0]-1) << "\n";
        omegaPhy(part[0]-1) |= Domain(dim,e.second);
      }
      else if (ptag == 2) { // gmsh tag of pml volume/surface - TODO unify with GetTopology
        gmsh::model::addPhysicalGroup(dim, {e.second}, e.second);
        gmsh::model::setPhysicalName(dim, e.second, "omegaPml_" + std::to_string(part[0]-1) );
        std::cout << "Set up omega_i pml, i=" << (part[0]-1) << "\n";
        omegaPml(part[0]-1) |= Domain(dim,e.second);
      }
    }

    if ( (pdim == dim) && (e.first == (dim-1)) ) {
      if (ptag == 1) {
        gmsh::model::addPhysicalGroup(dim-1, {e.second}, e.second);
        gmsh::model::setPhysicalName(dim-1, e.second, "sigmaPhy_" + std::to_string(part[0]-1) + "_" + std::to_string(part[1]-1) );
        std::cout << "Set up sigma_ij phy, i=" << (part[0]-1) << ", j=" << (part[1]-1) << "\n";
        sigmaPhy(part[0]-1,part[1]-1) |= Domain(dim-1,e.second);
        sigmaPhy(part[1]-1,part[0]-1) |= Domain(dim-1,e.second);
        topology[part[0]-1].push_back(part[1]-1);
        topology[part[1]-1].push_back(part[0]-1);
      }
      else if (ptag == 2) {
        gmsh::model::addPhysicalGroup(dim-1, {e.second}, e.second);
        gmsh::model::setPhysicalName(dim-1, e.second, "sigmaPml_" + std::to_string(part[0]-1) + "_" + std::to_string(part[1]-1) );
        std::cout << "Set up sigma_ij pml, i=" << (part[0]-1) << ", j=" << (part[1]-1) << "\n";
        sigmaPml(part[0]-1,part[1]-1) |= Domain(dim-1,e.second);
        sigmaPml(part[1]-1,part[0]-1) |= Domain(dim-1,e.second);
        topology[part[0]-1].push_back(part[1]-1);
        topology[part[1]-1].push_back(part[0]-1);
      }
    }

    for(unsigned t = 0; t < tagNameBC.size(); t++) {
      if ( (e.first == (dim-1)) && (pdim == (dim-1)) && ( ptag == tagNameBC[t].first ) ) {
        std::cout << "Set up boundary of tag " << tagNameBC[t].first << " and name " << tagNameBC[t].second << "\n";
        gmsh::model::addPhysicalGroup(dim-1, {e.second}, e.second);
        gmsh::model::setPhysicalName(dim-1, e.second, tagNameBC[t].second + "_" + std::to_string(part[0]-1) );
        gammaBC[t](part[0]-1) |= Domain(dim-1, e.second);
      }
    }

  }
}
