void Nacelle(const double h_near=0.01, const double h_far=0.02, const double Lx=3., const double Ly=2.5, const double L_duct = -0.3, int ElementOrder=2, int Npml=2);
void partitionChess(int Nx, int Ny);
void partitionMetis(unsigned int nDom);
void GetTopologyPml(std::vector< std::vector< unsigned int > > &topology, gmshddm::domain::Subdomain &omega, gmshddm::domain::Subdomain &omega_pml, gmshddm::domain::Interface &sigma, gmshddm::domain::Interface &sigma_pml, std::vector<gmshddm::domain::Subdomain> &gammaBC, std::vector< std::pair<int,std::string> > tagNameBC, int ndim = 2); 
void GetTopology(std::vector< std::vector< unsigned int > > &topology, gmshddm::domain::Subdomain &omega, gmshddm::domain::Interface &sigma, std::vector<gmshddm::domain::Subdomain> &gammaBC, std::vector< std::pair<int,std::string> > tagNameBC, int ndim = 2); 
void getInputMode(double z, int m, int n, double w, double M, std::complex<double> &kzmn, double &krmn, gmshfem::function::ScalarFunction< std::complex<double> > &psi, double Rin=0.3586206896556000); 
