void partitionMetis(unsigned int nDom);

void partitionChess(int Nx, int Ny, std::map<std::pair<int, int>, std::pair<int, int>> &parents, std::map<std::pair<int, int>, std::vector<int>> &partitions);

void GetTopology(std::vector< std::vector< unsigned int > > &topology, gmshddm::domain::Subdomain &omega,
  gmshddm::domain::Interface &sigma, std::vector<gmshddm::domain::Subdomain> &gammaBC, std::vector< std::pair<int,std::string> > tagNameBC,
  std::map<std::pair<int, int>, std::pair<int, int>> parents={}, std::map<std::pair<int, int>, std::vector<int>> partitions={}, int dim=2);

void GetTopologyPml(std::vector< std::vector< unsigned int > > &topology, gmshddm::domain::Subdomain &omegaPhy,
  gmshddm::domain::Subdomain &omegaPml, gmshddm::domain::Interface &sigmaPhy, gmshddm::domain::Interface &sigmaPml,
  std::vector<gmshddm::domain::Subdomain> &gammaBC, std::vector< std::pair<int,std::string> > tagNameBC,
  std::map<std::pair<int, int>, std::pair<int, int>> parents={}, std::map<std::pair<int, int>, std::vector<int>> partitions={}, int dim=2);
