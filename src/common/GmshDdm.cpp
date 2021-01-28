#include "GmshDdm.h"

#include "gmshddmDefines.h"
#include "petscsys.h" // initialize and finalize MPI automatically, #include "mpi.h"

#include <gmshfem/ArgsManager.h>
#include <gmshfem/Exception.h>
#include <gmshfem/GmshFem.h>
#include <gmshfem/Message.h>

namespace gmshddm
{


  namespace common
  {


    void info(gmshfem::common::ArgsManager *argsManager)
    {
      gmshfem::msg::print << gmshfem::msg::endl;
      gmshfem::msg::print << "###################" << gmshfem::msg::endl;
      gmshfem::msg::print << "#  G m s h D D M  #" << gmshfem::msg::endl;
      gmshfem::msg::print << "###################" << gmshfem::msg::endl;
      gmshfem::msg::print << "# Version: " << GMSHDDM_MAJOR_VERSION << "." << GMSHDDM_MINOR_VERSION << "." << GMSHDDM_PATCH_VERSION << gmshfem::msg::endl;
      gmshfem::msg::print << "# Build date: " << GMSHDDM_DATE << gmshfem::msg::endl;
      gmshfem::msg::print << "# Build host: " << GMSHDDM_HOST << gmshfem::msg::endl;
      gmshfem::msg::print << "# Packager: " << GMSHDDM_PACKAGER << gmshfem::msg::endl;
      gmshfem::msg::print << "# Build OS: " << GMSHDDM_OS << gmshfem::msg::endl;
      gmshfem::msg::print << "# Build options: " << GMSHDDM_CONFIG_OPTIONS << gmshfem::msg::endl;
      gmshfem::msg::print << "# CXX flags: " << GMSHDDM_CXX_FLAGS << gmshfem::msg::endl;
      gmshfem::msg::print << "#" << gmshfem::msg::endl;
      gmshfem::msg::print << "#> GmshFEM:" << gmshfem::msg::endl;
      gmshfem::msg::print << "#> Version: " << argsManager->gmshFem()->version() << gmshfem::msg::endl;
      gmshfem::msg::print << "#> Build date: " << argsManager->gmshFem()->date() << gmshfem::msg::endl;
      gmshfem::msg::print << "#> Build host: " << argsManager->gmshFem()->host() << gmshfem::msg::endl;
      gmshfem::msg::print << "#> Packager: " << argsManager->gmshFem()->packager() << gmshfem::msg::endl;
      gmshfem::msg::print << "#> Build OS: " << argsManager->gmshFem()->os() << gmshfem::msg::endl;
      gmshfem::msg::print << "#> Build options: " << argsManager->gmshFem()->configOptions() << gmshfem::msg::endl;
      gmshfem::msg::print << "#> CXX flags: " << argsManager->gmshFem()->cxxFalgs() << gmshfem::msg::endl;

      gmshfem::msg::print << gmshfem::msg::endl;
    }

    void version(gmshfem::common::ArgsManager *argsManager)
    {
      gmshfem::msg::print << "GmshDDM " << GMSHDDM_MAJOR_VERSION << "." << GMSHDDM_MINOR_VERSION << "." << GMSHDDM_PATCH_VERSION << gmshfem::msg::endl;
    }

    void updateCommand(gmshfem::common::GmshFem *gmshfem)
    {
      gmshfem::common::ArgsManager *argsManager = gmshfem->getArgsManager();
      for(auto it = argsManager->begin(); it != argsManager->end(); ++it) {
        if((*it)->name() == "info") {
          static_cast< gmshfem::common::UnaryCL * >(*it)->action(info);
        }
        else if((*it)->name() == "version") {
          static_cast< gmshfem::common::UnaryCL * >(*it)->action(version);
        }
      }
    }

    GmshDdm::GmshDdm(int argc, char **argv) :
      _gmshFem(nullptr)
    {
      _gmshFem = new gmshfem::common::GmshFem(argc, argv, "GmshDDM", updateCommand);
    }

    GmshDdm::~GmshDdm()
    {
      if(_gmshFem) {
        delete _gmshFem;
      }
    }

    void GmshDdm::setVerbosity(const int verbose)
    {
      if(!_gmshFem) {
        throw gmshfem::common::Exception("GmshDDM is not initialized");
      }
      _gmshFem->setVerbosity(verbose);
    }

    void GmshDdm::userDefinedParameter(int &value, const std::string &name) const
    {
      if(!_gmshFem) {
        throw gmshfem::common::Exception("GmshDDM is not initialized");
      }
      _gmshFem->userDefinedParameter(value, name);
    }

    void GmshDdm::userDefinedParameter(double &value, const std::string &name) const
    {
      if(!_gmshFem) {
        throw gmshfem::common::Exception("GmshDDM is not initialized");
      }
      _gmshFem->userDefinedParameter(value, name);
    }

    void GmshDdm::userDefinedParameter(float &value, const std::string &name) const
    {
      if(!_gmshFem) {
        throw gmshfem::common::Exception("GmshDDM is not initialized");
      }
      _gmshFem->userDefinedParameter(value, name);
    }

    void GmshDdm::userDefinedParameter(std::string &value, const std::string &name) const
    {
      if(!_gmshFem) {
        throw gmshfem::common::Exception("GmshDDM is not initialized");
      }
      _gmshFem->userDefinedParameter(value, name);
    }

    void GmshDdm::userDefinedParameter(bool &value, const std::string &name) const
    {
      if(!_gmshFem) {
        throw gmshfem::common::Exception("GmshDDM is not initialized");
      }
      _gmshFem->userDefinedParameter(value, name);
    }
    
    
    // Functions
    
    unsigned int getMPISize()
    {
      int MPI_size;
      unsigned int MPI_Size;
      MPI_Comm_size(MPI_COMM_WORLD, &MPI_size);
      MPI_Size = (unsigned int)MPI_size;
      return MPI_Size;
    }

    unsigned int getMPIRank()
    {
      int MPI_rank;
      unsigned int MPI_Rank;
      MPI_Comm_rank(MPI_COMM_WORLD, &MPI_rank);
      MPI_Rank = (unsigned int)MPI_rank;
      return MPI_Rank;
    }
    
    bool isItMySubdomain(const unsigned int iDom)
    {
      if(getMPIRank() > iDom) return false;
      return iDom % getMPISize() == getMPIRank();
    }
    
    unsigned int rankOfSubdomain(const unsigned int iDom)
    {
      return iDom % getMPISize();
    }


  } // namespace common


} // namespace gmshddm
