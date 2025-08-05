#ifndef PADE_UTILS_H
#define PADE_UTILS_H

#include <complex>
#include <string>
#include <cmath>
#include <gmshfem/ScalarFunction.h>
#include <petsc.h>

struct PadeCoefs {
  unsigned N, M;
  std::vector<double> c;
  PetscScalar eitheta, eitheta2;

  unsigned fieldOrder;

  PadeCoefs(unsigned N, double theta, unsigned order = 1) :
    N(N), M(N*2+1), fieldOrder(order)
  {
    for (unsigned i = 0; i < N; i++) {
      constexpr double pi = 3.14159265358979323846;
      double newC = std::tan((i+1)* pi / M);
      c.push_back(newC);
    }
    eitheta = PetscScalar(cos(theta), sin(theta));
    eitheta2 = PetscScalar(cos(theta/2), sin(theta/2));
  }
};


#endif // PADE_UTILS_H