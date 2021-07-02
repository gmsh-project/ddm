void Nacelle(const double h_near=0.4, const double h_far=0.4, const double D=4., const double R=3., const int ElementOrder=2, const double L_pml=0.6);
void Nacelle2D(const double h_near=0.01, const double h_far=0.02, const double Lx=3., const double Ly=2.5, const double L_duct=-0.3, int ElementOrder=2, int Npml=2);
void getInputMode(double z, int m, int n, double w, double M, std::complex<double> &kzmn, double &krmn, gmshfem::function::ScalarFunction< std::complex<double> > &psi, int dim, double Rin = 0.3586206896556000);
