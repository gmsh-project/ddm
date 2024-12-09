#pragma once

#include <gmsh.h>
#include <gmshfem/Domain.h>
#include <gmshfem/ScalarFunction.h>
#include <map>
#include <tuple>
#include <vector>
#include <fstream>
#include <optional>
#include <variant>
#include "AbstractMesh.h"

namespace example
{
  // West-East: X, North-South: Y, Bottom-Top: Z
  enum DIR {
    WEST,
    NORTH,
    EAST,
    SOUTH,
    BOTTOM,
    TOP,
    NONE
  };

  struct Geometry {
    double x0 = 0;
    double y0 = 0;
    double z0 = 0;
    double Lx = 1;
    double Ly = 1;
    double Lz = 1;
    // Partitions
    int nx = 2;
    int ny = 2;
    int nz = 2;

    int domIdx(int i, int j, int k) const;
    std::optional<int> getNeighbor(int tag, DIR dir) const;
    std::optional<int> getNeighbor(int i, int j, int k, DIR dir) const;
    int getIndexX(int n) const;
    int getIndexY(int n) const;
    int getIndexZ(int n) const;
    int nDoms() const;

    void serialize(std::ofstream &stream) const;
    static Geometry deserialize(std::ifstream &stream);
  };


  class CartesianBoxesMesh;

  class Subdomain
  {
    friend class CartesianBoxesMesh;

   private:
    int tag;
    gmshfem::domain::Domain _volume;
    gmshfem::domain::Domain _overlap; // For later
    gmshfem::domain::Domain _overlapBoundary; // For later
    gmshfem::domain::Domain _gammaBoundary; // For later
    gmshfem::domain::Domain _physicalBoundary;
    std::map< int, gmshfem::domain::Domain > _couplingInterfaces;
    //gmshfem::domain::Domain _src; // Arbitrary point, TMP
    using EdgeDirectionId = std::array<DIR, 3>;
    std::map<EdgeDirectionId, gmshfem::domain::Domain> _edges;
    using CornerDirectionId = std::array<bool, 3>;
    std::map<CornerDirectionId, gmshfem::domain::Domain> _corners;
    std::map<DIR, gmshfem::domain::Domain> _faces;

    const CartesianBoxesMesh& _parentMesh;

   public:
    Subdomain() = delete;
    Subdomain(int tag, const CartesianBoxesMesh& parentMesh);
    gmshfem::domain::Domain getVolume() const;
    gmshfem::domain::Domain getPhysicalBoundary() const;
    gmshfem::domain::Domain getOverlapVolume() const;
    gmshfem::domain::Domain getOverlapVolumeBoundary() const;
    gmshfem::domain::Domain getGammaOverlap() const;
    const std::map<EdgeDirectionId, gmshfem::domain::Domain>& getEdges() const;
    std::vector<gmshfem::domain::Domain> getEdges(DIR dir) const; // The 4 edges in the direction dir
    const std::map<CornerDirectionId, gmshfem::domain::Domain>& getCorners() const;
    const std::map<DIR, gmshfem::domain::Domain>& getFaces() const;
    bool isBoundary(DIR dir) const;
    const std::map< int, gmshfem::domain::Domain > &getCoupling() const;
    void serialize(std::ofstream& stream) const;
    static Subdomain deserialize(std::ifstream& stream, CartesianBoxesMesh& parentMesh);
  };

  class CartesianBoxesMesh : public AbstractMesh
  {
   private:
    Geometry _geo;
    std::vector< Subdomain > _domains;
    std::vector<std::pair<int, gmshfem::domain::Domain> > _src; // (subdomain owning it, FEM domain of the point)

    using EdgeDirectionId = std::array<DIR, 3>;
    using CornerDirectionId = std::array<bool, 3>;

    // Store physical tags
    std::map<DIR, int> _globalFaces;
    std::map<EdgeDirectionId, int> _globalEdges;
    std::map<CornerDirectionId, int> _globalCorners;
    unsigned _nOverlap;
    // TODO: add point sources

   public:
    CartesianBoxesMesh(Geometry geo, std::variant<double, AbstractMesh::DensityCallback> lcOrCallback, unsigned noverlap, std::vector< std::tuple< double, double, double > > sourcePosition, const std::string& name);
    CartesianBoxesMesh(const std::string& path);
    const Subdomain &subdomain(int i, int j, int k) const;
    const Subdomain &subdomain(int idom) const;
    const Geometry& getGeometry() const;

    virtual gmshfem::domain::Domain getOmegaAll() const override;
    virtual gmshfem::domain::Domain getGammaAll() const override;
    virtual gmshfem::domain::Domain getOmega(unsigned idom) const override;
    virtual gmshfem::domain::Domain getGamma(unsigned idom) const override;
    virtual std::vector< std::pair< int, gmshfem::domain::Domain > > getNonOverlappingInterfaces(unsigned idom) const override;
    virtual unsigned nDom() const override;
    virtual std::vector< std::vector< unsigned int > > genTopology() const override;

    virtual gmshfem::domain::Domain getOmegaOverlap(unsigned idom) const override
    {
      return subdomain(idom).getOverlapVolume();
    }
    virtual gmshfem::domain::Domain getOverlapBoundary(unsigned idom) const override
    {
      return subdomain(idom).getOverlapVolumeBoundary();
    }

    virtual gmshfem::domain::Domain getGammaOverlap(unsigned idom) const override;

    gmshfem::domain::Domain getGlobalFace(DIR dir) const;
    gmshfem::domain::Domain getGlobalEdge(EdgeDirectionId) const;
    gmshfem::domain::Domain getGlobalCorner(CornerDirectionId) const;
    const std::vector<std::pair<int, gmshfem::domain::Domain> >& getSrc() const
    {
      return _src;
    }
    virtual std::vector< gmshfem::domain::Domain > getAllSources() const override
    {
      std::vector< gmshfem::domain::Domain > result;
      for (const auto& src : _src) {
        result.push_back(src.second);
      }
      return result;
    }


    void serialize(const std::string &path) const;
    void saveSplittedMesh(const std::string &path) const;

    struct {
      using Point = std::tuple< int, int, int >;
      std::map< Point, std::vector< int > > volumeEntities;
      std::map< Point, int > volumeEntitiesTag;
      std::map< Point, std::vector< int > > domainsXY, domainsXZ, domainsYZ;
      std::map< Point, int > domainsXYTag, domainsXZTag, domainsYZTag;
      std::map< Point, std::vector< int > > edgesX, edgesY, edgesZ;
      std::map< Point, int > edgesXTag, edgesYTag, edgesZTag;
      std::vector<std::tuple<int, int, int>> sourceTags; // Dom, entity, tag

      // Overlap data
      std::map< Point, int > volumeOverlapTag;
      std::map< Point, std::vector< int > > volumeOverlapEntities;
      std::map< Point, int > surfaceOverlapTag;
      std::map< Point, std::vector< int > > surfaceOverlapEntities;
      std::map< Point, int > overlapOfGammaTag;
      std::map< Point, std::vector< int > > overlapOfGammaEntities;
    } splitMeshData;
  };

} // namespace example