#include <PetscInterface.h>
#include <algorithm>
#include <chrono>
#include <gmsh.h>
#include <gmshfem/DistributedField.h>
#include <gmshfem/Formulation.h>
#include <gmshfem/GmshFem.h>
#include <gmshfem/MatrixFactory.h>
#include <gmshfem/Solver.h>
#include <gmshfem/SolverMonitor.h>
#include <gmshfem/VectorFactory.h>
#include <thread>
#include <gmshfem/CSVio.h>

#include <gmshddm/GmshDdm.h>
#include <gmshddm/Formulation.h>
#include <gmshddm/SubdomainField.h>
#include <gmshddm/InterfaceField.h>
#include <gmshddm/Solvers.h>

using namespace gmshfem;
using namespace gmshfem::common;
using namespace gmshfem::problem;
using namespace gmshfem::domain;
using namespace gmshfem::field;
using namespace gmshfem::function;
using namespace gmshfem::post;
using namespace gmshfem::equation;
using namespace gmshfem::msg;

class MonitorL2Error : public gmshfem::system::AbstractMonitor
{
private:
  Domain dom;
  DistributedField<std::complex<double>, Form::Form0> &field;
  DistributedField<std::complex<double>, Form::Form0> &UnknownField;
  double normSol;
  Formulation<std::complex<double>> &formulation;
  std::unique_ptr<CSVio> file;

public:
  MonitorL2Error(const std::string& name, Domain dom, DistributedField<std::complex<double>, Form::Form0> &field, DistributedField<std::complex<double>, Form::Form0> &UnknownField, Formulation<std::complex<double>> &form) : dom(dom), field(field), UnknownField(UnknownField), formulation(form)
  {
    auto rank = gmshfem::common::GmshFem::getMPIRank();
    if (rank == 0)
      file = std::make_unique<CSVio>("l2_error_" + name);
    // COMPUTE SOL NORM, REDUCE, IN CALLBACK: set values into field
    normSol = gmshfem::common::GmshFem::reductionSum(real(integrate((field)*conj(field), dom, "Gauss6")));
    if (rank == 0)
      msg::info << "Initalize L2 monitor with " << normSol << msg::endl;
  }

  virtual PetscErrorCode Monitor(KSP ksp, PetscInt n, PetscReal rnorm)
  {
    auto MPI_Rank = gmshfem::common::GmshFem::getMPIRank();

    Vec x;
    VecType t;
    PetscInt size;
    KSPBuildSolution(ksp, nullptr, &x);
    VecGetType(x, &t);

    VecGhostUpdateBegin(x, INSERT_VALUES, SCATTER_FORWARD);
    VecGhostUpdateEnd(x, INSERT_VALUES, SCATTER_FORWARD);
    Vec x_local;
    VecGhostGetLocalForm(x, &x_local);
    VecGetLocalSize(x_local, &size);

    std::vector<std::complex<double>> values;
    PetscScalar *array;
    VecGetArray(x_local, &array);
    gmshfem::system::PetscInterface<std::complex<double>, PetscScalar> interface;
    values.resize(size);

    interface(values, array, size);

    VecRestoreArray(x_local, &array);
    formulation.setSolutionIntoFields(formulation.reorderGlobalDofs(values));

    double normErr = gmshfem::common::GmshFem::reductionSum(real(integrate((field - UnknownField) * conj(field - UnknownField), dom, "Gauss6")));

    if (MPI_Rank == 0)
    {
      msg::info << "Monitor called " << n << " and rnorm " << rnorm << ". Rel L² error is: " << sqrt(normErr / normSol) << msg::endl;
      *file << sqrt(normErr / normSol) << csv::endl;
    }

    return PETSC_SUCCESS;
  }
};

class MonitorL2ErrorDDM : public gmshfem::system::AbstractMonitor
{
private:
  Domain dom;
  DistributedField<std::complex<double>, Form::Form0> &field;
  Field<std::complex<double>, Form::Form0> &UnknownField;
  double normSol;
  gmshddm::problem::Formulation<std::complex<double>> &formulation;
  std::vector<Vec> intermediates;
  std::unique_ptr<CSVio> file;

public:
  MonitorL2ErrorDDM(const std::string& name, Domain dom, DistributedField<std::complex<double>, Form::Form0> &field, Field<std::complex<double>, Form::Form0> &UnknownField, gmshddm::problem::Formulation<std::complex<double>> &form) : dom(dom), field(field), UnknownField(UnknownField), formulation(form)
  {
    // COMPUTE SOL NORM, REDUCE, IN CALLBACK: set values into field
    normSol = gmshfem::common::GmshFem::reductionSum(real(integrate((field)*conj(field), dom, "Gauss6")));
    if (gmshfem::common::GmshFem::getMPIRank() == 0)
    {
      msg::info << "Initalize L2 monitor with " << normSol << msg::endl;
      file = std::make_unique<CSVio>("l2_error_" + name);
      *file << 1.0 << csv::endl;
    }
  }

  ~MonitorL2ErrorDDM()
  {
    auto MPI_Rank = gmshfem::common::GmshFem::getMPIRank();

    if (MPI_Rank == 0)
      msg::info << "Destroying monitor..." << msg::endl;

    unsigned i = 0;
    for (Vec v : intermediates)
    {
      formulation._fromPetscToFullSolution(v, true);
      ++i;

      double normErr = gmshfem::common::GmshFem::reductionSum(real(integrate((field - UnknownField) * conj(field - UnknownField), dom, "Gauss6")));
      // double normErr = (real(integrate((field - UnknownField) * conj(field - UnknownField), dom, "Gauss6")));
      // save(UnknownField, dom, "uddm_" + std::to_string(MPI_Rank) + "_" + std::to_string(i));
      // save(field, dom, "refddm_" + std::to_string(MPI_Rank) + "_" + std::to_string(i));
      if (MPI_Rank == 0)
      {
        msg::info << "Step " << i << ", L² is " << sqrt(normErr / normSol) << msg::endl;
        *file << sqrt(normErr / normSol) << csv::endl;
      }
    }
  }

  virtual PetscErrorCode Monitor(KSP ksp, PetscInt n, PetscReal rnorm)
  {
    auto MPI_Rank = gmshfem::common::GmshFem::getMPIRank();

    Vec x;
    VecType t;
    PetscInt size;
    KSPBuildSolution(ksp, nullptr, &x);
    VecGetLocalSize(x, &size);
    if (MPI_Rank == 0)
      msg::info << "Monitor called " << n << " local size is " << size << msg::endl;

    Vec dup;
    VecDuplicate(x, &dup);
    VecCopy(x, dup);
    intermediates.push_back(dup);
    // formulation._fromPetscToFullSolution(x, true);
    // save(UnknownField - field, dom, "deltaddm_" + std::to_string(MPI_Rank) + "_" + std::to_string(n));
    // save(UnknownField, dom, "uddm_" + std::to_string(MPI_Rank) + "_" + std::to_string(n));
    /*save(UnknownField, dom, "uddm_" + std::to_string(MPI_Rank) + "_" + std::to_string(n));
    save(field, dom, "refddm_" + std::to_string(MPI_Rank) + "_" + std::to_string(n));*/

    /*VecGetType(x, &t);

    VecGhostUpdateBegin(x, INSERT_VALUES, SCATTER_FORWARD);
    VecGhostUpdateEnd(x, INSERT_VALUES, SCATTER_FORWARD);
    Vec x_local;
    VecGhostGetLocalForm(x, &x_local);
    VecGetLocalSize(x_local, &size);

    std::vector< std::complex< double > > values;
    PetscScalar *array;
    VecGetArray(x_local, &array);
    gmshfem::system::PetscInterface< std::complex< double >, PetscScalar > interface;
    values.resize(size);

    interface(values, array, size);

    VecRestoreArray(x_local, &array);
    formulation.setSolutionIntoFields(formulation.reorderGlobalDofs(values));

*/
    // double normErr = gmshfem::common::GmshFem::reductionSum(real(integrate((field - UnknownField) * conj(field - UnknownField), dom, "Gauss6")));
    // double normErr = (real(integrate((field - UnknownField) * conj(field - UnknownField), dom, "Gauss6")));

    // if(MPI_Rank == 0)
    //   msg::info << MPI_Rank << " Monitor called " << n << " and rnorm " << rnorm << ". Rel L² error is: " << normErr / normSol << msg::endl;

    return PETSC_SUCCESS;
  }
};

void genMesh(double L, double H, unsigned nx, unsigned ny, double lc, unsigned overlapSize)
{
  namespace geo = gmsh::model::geo;

  // TODO: Moving source
  double xsrc = 0.1425;
  double ysrc = 0.1325;

  gmsh::model::add("genMesh");
  double dx = L / nx;
  double dy = H / ny;
  double delta = lc * overlapSize;
  if (delta > dx || delta > dy)
    throw Exception("Overlap too big!");

  // points[i][j] with i the x axis and j the y axis. Each subdomain has 4 points in a direction, but offset of 3
  // because of sharing
  std::vector<std::vector<int>> points(1 + 3 * nx, std::vector<int>(1 + 3 * ny));

  // All points
  for (unsigned i = 0; i < nx; ++i)
  {
    for (unsigned j = 0; j < ny; ++j)
    {
      double x = i * dx;
      double y = j * dy;
      points[3 * i][3 * j] = gmsh::model::geo::addPoint(x, y, 0., lc);
      points[3 * i + 1][3 * j] = gmsh::model::geo::addPoint(x + delta, y, 0., lc);
      points[3 * i + 2][3 * j] = gmsh::model::geo::addPoint(x + dx - delta, y, 0., lc);

      points[3 * i][3 * j + 1] = gmsh::model::geo::addPoint(x, y + delta, 0., lc);
      points[3 * i + 1][3 * j + 1] = gmsh::model::geo::addPoint(x + delta, y + delta, 0., lc);
      points[3 * i + 2][3 * j + 1] = gmsh::model::geo::addPoint(x + dx - delta, y + delta, 0., lc);

      points[3 * i][3 * j + 2] = gmsh::model::geo::addPoint(x, y + dy - delta, 0., lc);
      points[3 * i + 1][3 * j + 2] = gmsh::model::geo::addPoint(x + delta, y + dy - delta, 0., lc);
      points[3 * i + 2][3 * j + 2] = gmsh::model::geo::addPoint(x + dx - delta, y + dy - delta, 0., lc);

      if (j == (ny - 1))
      {
        points[3 * i][3 * j + 3] = gmsh::model::geo::addPoint(x, y + dy, 0., lc);
        points[3 * i + 1][3 * j + 3] = gmsh::model::geo::addPoint(x + delta, y + dy, 0., lc);
        points[3 * i + 2][3 * j + 3] = gmsh::model::geo::addPoint(x + dx - delta, y + dy, 0., lc);
      }

      if (i == (nx - 1))
      {
        points[3 * i + 3][3 * j] = gmsh::model::geo::addPoint(x + dx, y, 0., lc);
        points[3 * i + 3][3 * j + 1] = gmsh::model::geo::addPoint(x + dx, y + delta, 0., lc);
        points[3 * i + 3][3 * j + 2] = gmsh::model::geo::addPoint(x + dx, y + dy - delta, 0., lc);
        if (j == (ny - 1))
        {
          points[3 * i + 3][3 * j + 3] = gmsh::model::geo::addPoint(x + dx, y + dy, 0., lc);
        }
      }
    }
  }

  // There are 24 lines on each subdomain. Some are duplicated!
  struct SubdomainLines
  {
    // All ids in order [bottom, right, up, left]
    // Lines are always pointing to the right or upward
    int inner[4];        // Inne square
    int outer[4];        // Interior parts (corner excluded) of outer square
    int cornerLines[16]; // 4 * cornerId + edgeId,
  };

  std::vector<std::vector<SubdomainLines>> lines(nx, std::vector<SubdomainLines>(ny));

  // All lines
  for (unsigned i = 0; i < nx; ++i)
  {
    for (unsigned j = 0; j < ny; ++j)
    {
      auto &sub = lines[i][j];
      sub.inner[0] = geo::addLine(points[3 * i + 1][3 * j + 1], points[3 * i + 2][3 * j + 1]);
      sub.inner[1] = geo::addLine(points[3 * i + 2][3 * j + 1], points[3 * i + 2][3 * j + 2]);
      sub.inner[2] = geo::addLine(points[3 * i + 1][3 * j + 2], points[3 * i + 2][3 * j + 2]);
      sub.inner[3] = geo::addLine(points[3 * i + 1][3 * j + 1], points[3 * i + 1][3 * j + 2]);

      // Always create bottom boundary, give it to previous subdomain
      sub.outer[0] = geo::addLine(points[3 * i + 1][3 * j], points[3 * i + 2][3 * j]);
      if (j > 0)
        lines[i][j - 1].outer[2] = sub.outer[0];

      // If I'm at the end, I create the last ones, otherwise I'll read them.
      if (i == (nx - 1))
        sub.outer[1] = geo::addLine(points[3 * i + 3][3 * j + 1], points[3 * i + 3][3 * j + 2]);
      if (j == (ny - 1))
        sub.outer[2] = geo::addLine(points[3 * i + 1][3 * j + 3], points[3 * i + 2][3 * j + 3]);

      sub.outer[3] = geo::addLine(points[3 * i][3 * j + 1], points[3 * i][3 * j + 2]);
      if (i > 0)
        lines[i - 1][j].outer[1] = sub.outer[3];

      // Always define the inner corners

      // Bottom left: right and up parts
      sub.cornerLines[1] = geo::addLine(points[3 * i + 1][3 * j], points[3 * i + 1][3 * j + 1]);
      sub.cornerLines[2] = geo::addLine(points[3 * i][3 * j + 1], points[3 * i + 1][3 * j + 1]);

      // Bottom right: up  and left parts
      sub.cornerLines[4 + 2] = geo::addLine(points[3 * i + 2][3 * j + 1], points[3 * i + 3][3 * j + 1]);
      sub.cornerLines[4 + 3] = geo::addLine(points[3 * i + 2][3 * j], points[3 * i + 2][3 * j + 1]);

      // top right: down  and left parts
      sub.cornerLines[8 + 0] = geo::addLine(points[3 * i + 2][3 * j + 2], points[3 * i + 3][3 * j + 2]);
      sub.cornerLines[8 + 3] = geo::addLine(points[3 * i + 2][3 * j + 2], points[3 * i + 2][3 * j + 3]);

      // top left: down and right parts
      sub.cornerLines[12 + 0] = geo::addLine(points[3 * i][3 * j + 2], points[3 * i + 1][3 * j + 2]);
      sub.cornerLines[12 + 1] = geo::addLine(points[3 * i + 1][3 * j + 2], points[3 * i + 1][3 * j + 3]);

      // Shared parts of corners
      // Left: always create, share if i > 0
      sub.cornerLines[3] = geo::addLine(points[3 * i][3 * j + 0], points[3 * i][3 * j + 1]);
      sub.cornerLines[12 + 3] = geo::addLine(points[3 * i][3 * j + 2], points[3 * i][3 * j + 3]);
      if (i > 0)
      {
        lines[i - 1][j].cornerLines[4 + 1] = sub.cornerLines[3];
        lines[i - 1][j].cornerLines[8 + 1] = sub.cornerLines[12 + 3];
      }

      // Bottom: always create
      sub.cornerLines[0] = geo::addLine(points[3 * i][3 * j + 0], points[3 * i + 1][3 * j + 0]);
      sub.cornerLines[4] = geo::addLine(points[3 * i + 2][3 * j + 0], points[3 * i + 3][3 * j + 0]);
      if (j > 0)
      {
        lines[i][j - 1].cornerLines[12 + 2] = sub.cornerLines[0];
        lines[i][j - 1].cornerLines[8 + 2] = sub.cornerLines[4];
      }

      // IF i'm the last col, add the right
      if (i == (nx - 1))
      {
        sub.cornerLines[4 + 1] = geo::addLine(points[3 * i + 3][3 * j + 0], points[3 * i + 3][3 * j + 1]);
        sub.cornerLines[8 + 1] = geo::addLine(points[3 * i + 3][3 * j + 2], points[3 * i + 3][3 * j + 3]);
      }

      if (j == (ny - 1))
      {
        sub.cornerLines[12 + 2] = geo::addLine(points[3 * i + 0][3 * j + 3], points[3 * i + 1][3 * j + 3]);
        sub.cornerLines[8 + 2] = geo::addLine(points[3 * i + 2][3 * j + 3], points[3 * i + 3][3 * j + 3]);
      }
    }
  }

  // Make the surfaces
  struct SubdomaineFaces
  {
    int inner;
    int corner[4];
    int edges[4];
  };

  std::vector<std::vector<SubdomaineFaces>> surfaces(nx, std::vector<SubdomaineFaces>(ny));

  for (unsigned i = 0; i < nx; ++i)
  {
    for (unsigned j = 0; j < ny; ++j)
    {
      auto &theseLines = lines[i][j];
      int loop = geo::addCurveLoop({theseLines.inner[0], theseLines.inner[1], -theseLines.inner[2], -theseLines.inner[3]});
      surfaces[i][j].inner = geo::addPlaneSurface({loop});

      // "Edges"
      loop = geo::addCurveLoop({theseLines.outer[0], theseLines.cornerLines[7], -theseLines.inner[0], -theseLines.cornerLines[1]});
      surfaces[i][j].edges[0] = geo::addPlaneSurface({loop});

      loop = geo::addCurveLoop({-theseLines.inner[1], theseLines.cornerLines[6], theseLines.outer[1], -theseLines.cornerLines[8]});
      surfaces[i][j].edges[1] = geo::addPlaneSurface({loop});

      loop = geo::addCurveLoop({theseLines.inner[2], theseLines.cornerLines[11], -theseLines.outer[2], -theseLines.cornerLines[13]});
      surfaces[i][j].edges[2] = geo::addPlaneSurface({loop});

      loop = geo::addCurveLoop({theseLines.inner[3], -theseLines.cornerLines[12], -theseLines.outer[3], theseLines.cornerLines[2]});
      surfaces[i][j].edges[3] = geo::addPlaneSurface({loop});

      // "Corners"
      for (int offset = 0; offset < 16; offset += 4)
      {
        loop = geo::addCurveLoop({theseLines.cornerLines[offset + 0], theseLines.cornerLines[offset + 1], -theseLines.cornerLines[offset + 2], -theseLines.cornerLines[offset + 3]});
        surfaces[i][j].corner[offset / 4] = geo::addPlaneSurface({loop});
      }
    }
  }

  // Add source
  int src = geo::addPoint(xsrc, ysrc, 0, lc);
  int iSrc = nx / 2;
  int jSrc = ny / 2;

  gmsh::model::geo::synchronize();
  gmsh::model::mesh::embed(0, {src}, 2, surfaces[0][0].inner);

  gmsh::model::mesh::generate();

  std::vector<int> omega_all, boundary_all;

  for (unsigned i = 0; i < nx; ++i)
  {
    for (unsigned j = 0; j < ny; ++j)
    {
      // gmsh::model::removePhysicalGroups();

      std::vector<int> inner, overlap, boundary;
      // Fill interior, overlap and boundary
      inner.push_back(surfaces[i][j].inner);
      omega_all.push_back(surfaces[i][j].inner);
      for (int k = 0; k < 4; ++k)
      {
        inner.push_back(surfaces[i][j].corner[k]);
        inner.push_back(surfaces[i][j].edges[k]);

        omega_all.push_back(surfaces[i][j].corner[k]);
        omega_all.push_back(surfaces[i][j].edges[k]);
      }

      if (i > 0)
      {
        overlap.push_back(surfaces[i - 1][j].edges[1]);
        overlap.push_back(surfaces[i - 1][j].corner[1]);
        overlap.push_back(surfaces[i - 1][j].corner[2]);

        // Left bnd
        boundary.push_back(lines[i - 1][j].inner[1]);
        boundary.push_back(lines[i - 1][j].cornerLines[4 + 3]);
        boundary.push_back(lines[i - 1][j].cornerLines[8 + 3]);

        if (j != 0)
          boundary.push_back(lines[i - 1][j - 1].cornerLines[8 + 3]);
        if (j != (ny - 1))
          boundary.push_back(lines[i - 1][j + 1].cornerLines[4 + 3]);
      }
      else
      {
        boundary.push_back(lines[i][j].outer[3]);
        boundary.push_back(lines[i][j].cornerLines[3]);
        boundary.push_back(lines[i][j].cornerLines[12 + 3]);

        boundary_all.push_back(lines[i][j].outer[3]);
        boundary_all.push_back(lines[i][j].cornerLines[3]);
        boundary_all.push_back(lines[i][j].cornerLines[12 + 3]);

        if (j != 0)
          boundary.push_back(lines[i][j - 1].cornerLines[15]);
        if (j != (ny - 1))
          boundary.push_back(lines[i][j + 1].cornerLines[3]);
      }

      if (j > 0)
      {
        overlap.push_back(surfaces[i][j - 1].edges[2]);
        overlap.push_back(surfaces[i][j - 1].corner[2]);
        overlap.push_back(surfaces[i][j - 1].corner[3]);

        // Bottom bnd
        boundary.push_back(lines[i][j - 1].inner[2]);
        boundary.push_back(lines[i][j - 1].cornerLines[8 + 0]);
        boundary.push_back(lines[i][j - 1].cornerLines[12 + 0]);

        if (i != 0)
          boundary.push_back(lines[i - 1][j - 1].cornerLines[8]);
        if (i != (nx - 1))
          boundary.push_back(lines[i + 1][j - 1].cornerLines[12]);
      }
      else
      {
        boundary.push_back(lines[i][j].outer[0]);
        boundary.push_back(lines[i][j].cornerLines[0]);
        boundary.push_back(lines[i][j].cornerLines[4]);

        boundary_all.push_back(lines[i][j].outer[0]);
        boundary_all.push_back(lines[i][j].cornerLines[0]);
        boundary_all.push_back(lines[i][j].cornerLines[4]);

        if (i != 0)
          boundary.push_back(lines[i - 1][j].cornerLines[4]);
        if (i != (nx - 1))
          boundary.push_back(lines[i + 1][j].cornerLines[0]);
      }

      if (i != (nx - 1))
      {
        overlap.push_back(surfaces[i + 1][j].edges[3]);
        overlap.push_back(surfaces[i + 1][j].corner[3]);
        overlap.push_back(surfaces[i + 1][j].corner[0]);

        // Right bnd
        // boundary.push_back(lines[i + 1][j].inner[3]);
        // boundary.push_back(lines[i + 1][j].cornerLines[4 + 1]);
        // boundary.push_back(lines[i + 1][j].cornerLines[8 + 1]);

        boundary.push_back(lines[i + 1][j].inner[3]);
        boundary.push_back(lines[i + 1][j].cornerLines[0 + 1]);
        boundary.push_back(lines[i + 1][j].cornerLines[12 + 1]);

        if (j != 0)
          boundary.push_back(lines[i + 1][j - 1].cornerLines[12 + 1]);
        if (j != (ny - 1))
          boundary.push_back(lines[i + 1][j + 1].cornerLines[1]);
      }
      else
      {
        boundary.push_back(lines[i][j].outer[1]);
        boundary.push_back(lines[i][j].cornerLines[4 + 1]);
        boundary.push_back(lines[i][j].cornerLines[8 + 1]);

        boundary_all.push_back(lines[i][j].outer[1]);
        boundary_all.push_back(lines[i][j].cornerLines[4 + 1]);
        boundary_all.push_back(lines[i][j].cornerLines[8 + 1]);

        if (j != 0)
          boundary.push_back(lines[i][j - 1].cornerLines[8 + 1]);
        if (j != (ny - 1))
          boundary.push_back(lines[i][j + 1].cornerLines[4 + 1]);
      }

      if (j != (ny - 1))
      {
        overlap.push_back(surfaces[i][j + 1].edges[0]);
        overlap.push_back(surfaces[i][j + 1].corner[1]);
        overlap.push_back(surfaces[i][j + 1].corner[0]);

        // top bnd
        boundary.push_back(lines[i][j + 1].inner[0]);
        boundary.push_back(lines[i][j + 1].cornerLines[2]);
        boundary.push_back(lines[i][j + 1].cornerLines[4 + 2]);

        if (i != 0)
          boundary.push_back(lines[i - 1][j + 1].cornerLines[4 + 2]);
        if (i != (nx - 1))
          boundary.push_back(lines[i + 1][j + 1].cornerLines[2]);
      }
      else
      {
        // top bnd
        boundary.push_back(lines[i][j].outer[2]);
        boundary.push_back(lines[i][j].cornerLines[8 + 2]);
        boundary.push_back(lines[i][j].cornerLines[12 + 2]);

        boundary_all.push_back(lines[i][j].outer[2]);
        boundary_all.push_back(lines[i][j].cornerLines[8 + 2]);
        boundary_all.push_back(lines[i][j].cornerLines[12 + 2]);

        if (i != 0)
          boundary.push_back(lines[i - 1][j].cornerLines[10]);
        if (i != (nx - 1))
          boundary.push_back(lines[i + 1][j].cornerLines[14]);
      }

      /*
      Corner of overlaps
      */
      if (i != 0 && j != 0)
      {
        // SW corner
        overlap.push_back(surfaces[i - 1][j - 1].corner[2]);
      }
      if (i != 0 && j != (ny - 1))
      {
        // NW corner
        overlap.push_back(surfaces[i - 1][j + 1].corner[1]);
      }
      if (i != (nx - 1) && j != 0)
      {
        // SE corner
        overlap.push_back(surfaces[i + 1][j - 1].corner[3]);
      }
      if (i != (nx - 1) && j != (ny - 1))
      {
        // NE corner
        overlap.push_back(surfaces[i + 1][j + 1].corner[0]);
      }

      gmsh::model::geo::synchronize();

      // Include corners ?

      gmsh::model::addPhysicalGroup(2, inner, 1 + 100 * (i + j * nx));
      gmsh::model::addPhysicalGroup(2, overlap, 2 + 100 * (i + j * nx));
      gmsh::model::addPhysicalGroup(1, boundary, 3 + 100 * (i + j * nx));

// Edges of subdomains
#define BOTTOM 4
#define RIGHT 5
#define TOP 6
#define LEFT 7

      std::vector<int> bottomBnd, rightBnd, topBnd, leftBnd;
      bottomBnd = {lines[i][j].outer[0], lines[i][j].cornerLines[0], lines[i][j].cornerLines[4]};
      rightBnd = {lines[i][j].outer[1], lines[i][j].cornerLines[5], lines[i][j].cornerLines[9]};
      topBnd = {lines[i][j].outer[2], lines[i][j].cornerLines[10], lines[i][j].cornerLines[14]};
      leftBnd = {lines[i][j].outer[3], lines[i][j].cornerLines[15], lines[i][j].cornerLines[3]};

      gmsh::model::addPhysicalGroup(1, bottomBnd, BOTTOM + 100 * (i + j * nx));
      gmsh::model::addPhysicalGroup(1, rightBnd, RIGHT + 100 * (i + j * nx));
      gmsh::model::addPhysicalGroup(1, topBnd, TOP + 100 * (i + j * nx));
      gmsh::model::addPhysicalGroup(1, leftBnd, LEFT + 100 * (i + j * nx));

      /*gmsh::model::addPhysicalGroup(2, {3}, 2, "overlap");
      gmsh::model::addPhysicalGroup(1, {l110}, 1, "gammaLat");
      gmsh::model::addPhysicalGroup(1, {l89, l910}, 2, "gammaTop");
      gmsh::model::addPhysicalGroup(1, {l12, l23}, 3, "gammaBottom");
      gmsh::model::addPhysicalGroup(0, {srcLoc}, 1, "src");*/
      if (i == 0 && j == 0)
        gmsh::model::addPhysicalGroup(0, {src}, 1);
      gmsh::model::geo::synchronize();

      // gmsh::write("mesh_" + std::to_string(i) + "_" + std::to_string(j) + ".msh");
    }
  }

  // Physical group of mono-domain sol
  gmsh::model::addPhysicalGroup(2, omega_all, 10);
  gmsh::model::addPhysicalGroup(1, boundary_all, 11);

  gmsh::write("full_mesh.msh");
}

int main(int argc, char **argv)
{
  using namespace std::chrono_literals;

  gmshddm::common::GmshDdm gmshDdm(argc, argv);
  unsigned int MPI_Rank = common::GmshFem::getMPIRank();
  unsigned MPI_Size = common::GmshFem::getMPISize();

  int order = 1;
  gmshDdm.userDefinedParameter(order, "order");
  unsigned nx{2}, ny{1};

  // if(MPI_Size != 2)
  //   throw Exception("Must run with 2 ranks! (Got " + std::to_string(MPI_Size) + ")");
  gmshDdm.userDefinedParameter(nx, "nx");
  gmshDdm.userDefinedParameter(ny, "ny");
  int overlapSize = 1;
  gmshDdm.userDefinedParameter(overlapSize, "overlapSize");

  double wavelength = 0.05;
  gmshDdm.userDefinedParameter(wavelength, "wavelength");

  double k = 2 * 3.1415 / wavelength;

  int iDom = MPI_Rank % nx;
  int jDom = MPI_Rank / nx;

  std::complex<double> k2Complex(k * k, -k * k * 0.0);
  std::complex<double> im(0., 1.0);

  /****
   * Gmsh part
   ****/
  if (MPI_Rank == 0)
  {
    genMesh(1, 1, nx, ny, wavelength / 10, overlapSize);
    // solveFullProblem(50, order, k);
  }
  common::GmshFem::BarrierMPI();
  // gmsh::open("mesh_" + std::to_string(iDom) + "_" + std::to_string(jDom) + ".msh");
  gmsh::open("full_mesh.msh");
  gmsh::model::mesh::createEdges();
  gmsh::model::mesh::createFaces();

  /****
   * Mono Domain part
   ****/
  Domain omegaAll(2, 10);

  Formulation<std::complex<double>> formulation("formulation_" + std::to_string(MPI_Rank));
  //*
  Domain omega(2, 1 + 100 * (iDom + jDom * nx));
  Domain overlap(2, 2 + 100 * (iDom + jDom * nx));
  Domain boundary(1, 3 + 100 * (iDom + jDom * nx));
  // Domain boundaryUp(1, 2);
  // Domain boundaryDown(1, 3);
  // Domain gamma = boundary | boundaryUp | boundaryDown;
  Domain src;
  if (iDom == 0 && jDom == 0)
    src = Domain(0, 1);

  DistributedField<std::complex<double>, Form::Form0> v("v", omega, overlap, FunctionSpaceTypeForm0::HierarchicalH1, order);

  formulation.integral(grad(dof(v)), grad(tf(v)), v.domain(), "Gauss6");
  formulation.integral(-k2Complex * dof(v), tf(v), v.domain(), "Gauss6");
  formulation.integral((im) * k * dof(v), tf(v), boundary, "Gauss6");
  if (iDom == 0 && jDom == 0)
    formulation.integral(-1, tf(v), src, "Gauss6");

  formulation.pre();
  formulation.preDistributed();
  formulation.assemble();
  formulation.solveDistributed(system::DISTRIBUTED_SOLVE_TYPE::DIRECT, false);
  decltype(v) v_backup = v;
  std::unique_ptr<system::AbstractMonitor> monitor = std::make_unique<MonitorL2Error>("oras", omega, v_backup, v, formulation);
  formulation.setMonitor(std::move(monitor));
  formulation.solveDistributed(system::DISTRIBUTED_SOLVE_TYPE::ORAS, false);

  save(v, omega, "v_" + std::to_string(MPI_Rank));
  save(v - v_backup, omega, "delta_" + std::to_string(MPI_Rank));
  auto vnorm = real(integrate((v)*conj(v), omega, "Gauss6"));
  auto error1 = real(integrate((v - v_backup) * conj(v - v_backup), omega, "Gauss6"));

  msg::print << "L2 absolute error in domain " << MPI_Rank << " : " << error1 << " and sol has norm " << vnorm << " so rel error is " << error1 / vnorm << msg::endl;
  double v_tot = common::GmshFem::reductionSum(vnorm);
  double err_tot = common::GmshFem::reductionSum(error1);
  if (MPI_Rank == 0)
    msg::print << "L2 absolute error in domain (total)): " << err_tot << " and sol has norm " << v_tot << " so rel error is " << err_tot / v_tot << msg::endl;

  /**
   * GmshDDM part (Non overlapping susbtructured)
   *
   *
   * */

  gmshddm::domain::Subdomain omegaDDM(nx * ny);
  gmshddm::domain::Subdomain gammaDDM(nx * ny);
  gmshddm::domain::Interface sigma(nx * ny);

  // Define topology
  std::vector<std::vector<unsigned int>> topology(nx * ny);
  for (unsigned int i = 0; i < nx; ++i)
  {
    for (unsigned int j = 0; j < ny; ++j)
    {
      unsigned int d = i + nx * j;
      if (i != 0)
        topology[d].push_back(d - 1);
      if (i != nx - 1)
        topology[d].push_back(d + 1);
      if (j != 0)
        topology[d].push_back(d - nx);
      if (j != ny - 1)
        topology[d].push_back(d + nx);
    }
  }

  // Populate subdomains and interface fields
  for (int i = 0; i < nx; ++i)
  {
    for (int j = 0; j < ny; ++j)
    {
      int d = i + nx * j;
      omegaDDM(d) = Domain(2, 1 + 100 * d);

      // Left border / interface
      if (i == 0)
      {
        gammaDDM(d) |= Domain(1, 100 * d + LEFT);
      }
      else
      {
        sigma(d, d - 1) = Domain(1, 100 * d + LEFT);
      }
      // Right border / interface
      if (i == nx - 1)
      {
        gammaDDM(d) |= Domain(1, 100 * d + RIGHT);
      }
      else
      {
        sigma(d, d + 1) = Domain(1, 100 * d + RIGHT);
      }
      // Bottom border / interface
      if (j == 0)
      {
        gammaDDM(d) |= Domain(1, 100 * d + BOTTOM);
      }
      else
      {
        sigma(d, d - nx) = Domain(1, 100 * d + BOTTOM);
      }
      // Top border / interface
      if (j == ny - 1)
      {
        gammaDDM(d) |= Domain(1, 100 * d + TOP);
      }
      else
      {
        sigma(d, d + nx) = Domain(1, 100 * d + TOP);
      }
    }
  }

  bool enableDDM = true;

  // Create DDM formulation
  gmshddm::problem::Formulation<std::complex<double>> formulationDDM("Helmholtz", topology);

  // Create fields
  gmshddm::field::SubdomainField<std::complex<double>, Form::Form0> u("u", omegaDDM | gammaDDM, FunctionSpaceTypeForm0::HierarchicalH1, order);
  gmshddm::field::InterfaceField<std::complex<double>, Form::Form0> g("g", sigma, FunctionSpaceTypeForm0::HierarchicalH1, order);
  // Tell to the formulation that g is field that have to be exchanged between subdomains
  formulationDDM.addInterfaceField(g);
  if (enableDDM)
  {
    std::string gauss = "Gauss6";
    // Add terms common to all RHS

    double khi = 0.25;
    gmshDdm.userDefinedParameter(khi, "khi");
    std::complex<double> S = k * (im + khi), dS = -im / (2*k);
    //std::complex<double> S = k * im * cos(khi / 2);
    //std::complex<double> dS = -im / (2*k) * exp(-im * khi / 2);

    for (unsigned int i = 0; i < nx * ny; ++i)
    {
      // VOLUME TERMS
      formulationDDM(i).integral(grad(dof(u(i))), grad(tf(u(i))), omegaDDM(i), gauss);
      formulationDDM(i).integral(-k2Complex * dof(u(i)), tf(u(i)), omegaDDM(i), gauss);
      formulationDDM(i).integral(im * k * dof(u(i)), tf(u(i)), gammaDDM(i), gauss);

      // Artificial source
      for (unsigned int jj = 0; jj < topology[i].size(); ++jj)
      {
        const unsigned int j = topology[i][jj];
        formulationDDM(i).integral(S * dof(u(i)), tf(u(i)), sigma(i, j), gauss);
        formulationDDM(i).integral(-dS * grad(dof(u(i))), grad(tf(u(i))), sigma(i, j), gauss);
        formulationDDM(i).integral(formulationDDM.artificialSource(-g(j, i)), tf(u(i)), sigma(i, j), gauss);
      }

      // INTERFACE TERMS
      for (unsigned int jj = 0; jj < topology[i].size(); ++jj)
      {
        const unsigned int j = topology[i][jj];
        formulationDDM(i, j).integral(dof(g(i, j)), tf(g(i, j)), sigma(i, j), gauss);
        formulationDDM(i, j).integral(formulationDDM.artificialSource(g(j, i)), tf(g(i, j)), sigma(i, j), gauss);
        formulationDDM(i, j).integral(-2 * S * u(i), tf(g(i, j)), sigma(i, j), gauss);
        formulationDDM(i, j).integral(2 * dS * grad(u(i)), grad(tf(g(i, j))), sigma(i, j), gauss);

      }
    }

    int domWithSrc = 0;
    formulationDDM(domWithSrc).integral(formulationDDM.physicalSource(-1), tf(u(domWithSrc)), src, gauss);

    formulationDDM.pre(false);
    formulationDDM.assemble();

    auto solver = gmshddm::problem::KSPIterativeSolver<std::complex<double>>("gmres");
    monitor = std::make_unique<MonitorL2ErrorDDM>("schur_khi_" + std::to_string(khi), omega, v_backup, u(MPI_Rank), formulationDDM);
    solver.setMonitor(std::move(monitor));
    formulationDDM.solve(solver, 1e-9, 1000);

    save(u.buildUnifiedField(), u.getLocalDomain(), "u_rank_" + std::to_string(MPI_Rank));

    save(u(MPI_Rank) - v, omega, "delta_ddm_" + std::to_string(MPI_Rank));
  }

  // Compute Mono Domain (last)
  // Declare everywhere for tag consistency
  Field<std::complex<double>, Form::Form0> vMono("v", omegaAll, FunctionSpaceTypeForm0::HierarchicalH1, order);

  if (true)
  {
    Formulation<std::complex<double>> formulationMono("formulation_mono");
    Domain omega = omegaAll;
    Domain boundary(1, 11);
    Domain src(0, 1);

    auto &v = vMono;

    formulationMono.integral(grad(dof(v)), grad(tf(v)), v.domain(), "Gauss6");
    formulationMono.integral(-k2Complex * dof(v), tf(v), v.domain(), "Gauss6");
    formulationMono.integral((im * k) * dof(v), tf(v), boundary, "Gauss6");
    // formulation.integral(-im * 0.5/k * grad(dof(v)), grad(tf(v)), boundary, "Gauss6");
    formulationMono.integral(-1, tf(v), src, "Gauss6");

    formulationMono.pre();
    formulationMono.assemble();
    formulationMono.solve();

    if (MPI_Rank == 0)
      save(v, omega, "v_mono_domain");
  }

  common::GmshFem::BarrierMPI();

  if (enableDDM)
    save(u(MPI_Rank) - vMono, omega, "delta_schur_" + std::to_string(MPI_Rank));
  save(v - vMono, omega, "delta_oras_" + std::to_string(MPI_Rank));
  save(v_backup - vMono, omega, "delta_mumps_mpi_" + std::to_string(MPI_Rank));

  // BEFORE L2 ERROR: Project Vmono on vBackup
  /*Formulation<std::complex<double>> proj("proj");
  proj.integral(dof(v_backup), tf(v_backup), omega, "Gauss6");
  proj.integral(-1., tf(v_backup), omega, "Gauss6");

  proj.pre();
  proj.assemble();
  proj.solve();
  save(v_backup, omega, "bk_" + std::to_string(MPI_Rank));*/

  return 0;
}
