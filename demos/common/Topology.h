void partitionMetis(unsigned int nDom);

void partitionChess(int Nx, int Ny, std::map<std::pair<int, int>, std::pair<int, int>> &parents, std::map<std::pair<int, int>, std::vector<int>> &partitions, bool source=0);
void partitionChess3D(int Nx, int Ny, int Nz, std::map<std::pair<int, int>, std::pair<int, int>> &parents, std::map<std::pair<int, int>, std::vector<int>> &partitions);

void GetTopology(std::vector< std::vector< unsigned int > > &topology, std::vector<gmshddm::domain::Subdomain> &omega,
  gmshddm::domain::Interface &sigma,
  std::vector<gmshddm::domain::Subdomain> &gammaBC, std::vector< std::pair<int,std::string> > tagNameBC,
  std::pair<gmshddm::domain::Interface, gmshddm::domain::Interface > &cornerInterface,
  std::map<std::pair<int, int>, std::pair<int, int>> parents={}, std::map<std::pair<int, int>, std::vector<int>> partitions={},
  int dim=2);
