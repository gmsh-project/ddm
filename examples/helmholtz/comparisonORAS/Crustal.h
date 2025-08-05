#ifndef CRUSTAL_H
#define CRUSTAL_H

#include <vector>
#include <array>
#include <memory>
#include <gmshfem/ScalarFunction.h>
#include <petsc.h>

namespace example
{
  struct OBS_Crustal {
    // Unit is meter, unlike in FreeFem that uses km
    static constexpr float h = 100;
    static constexpr std::array< float, 3 > pMin = {0.0, 0.0, 0.0};
    static constexpr std::array< float, 3 > pMax = {20e3, 102e3, 28.4e3};
    static constexpr size_t nx{201}, ny{1021}, nz{284};
    static gmshfem::function::ScalarFunction< PetscReal > getInterpolation();


    static OBS_Crustal &instance();
    static double callback(int dim, int tag, double x, double y, double z, double lc);
    OBS_Crustal();
    static void setFrequencyAndG(double frequency, double G);

   private:
    static std::unique_ptr< OBS_Crustal > _instance;
    std::vector< std::vector< std::vector< float > > > _data;
    std::vector< float > _zAverage;
    std::vector< float > _cumultiveSlowness;
    double G{10}, frequency{0.5};
  };
} // namespace example

#endif // CRUSTAL_H
