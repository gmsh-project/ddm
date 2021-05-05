void Nacelle(const double h_near=0.4, const double h_far=0.4, const double D=4., const double R=3., const int ElementOrder=2, const double L_pml=0.6);
void partitionMetis(unsigned int nDom);
void GetTopology(std::vector< std::vector< unsigned int > > &topology, gmshddm::domain::Subdomain &omega, gmshddm::domain::Interface &sigma, std::vector<gmshddm::domain::Subdomain> &gammaBC, std::vector< std::pair<int,std::string> > tagNameBC); 
void getInputMode(double z, int m, int n, double w, double M, std::complex<double> &kzmn, double &krmn, gmshfem::function::ScalarFunction< std::complex<double> > &psi, double Rin=0.3586206896556000);
