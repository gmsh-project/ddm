# Acoustic radiation from a turbofan engine intake

Dependency(ies):
* GmshDDM
* GmshFEM
* Gmsh

## Problem description

The routine solves a three-dimensional Helmholtz problem that represents the acoustic radiation from a generic turbofan engine intake.
The specificities of the boundary value problem are:
* an annular acoustic mode of azimuthal and radial order, respectively $`(m,n)`$ is imposed at the fan face. It physically represents the tonal noise generated from the blades of the rotating fan at a fixed frequency, called the Blade Passing Frequency (BPF). The selection of the mode $`(m,n)`$ and the BPF is guided by the Tyler-Sofrin analogy.
* an acoustic treatment, called the acoustic lining, may be imposed on the nacelle. It is described by an acoustic impedance in the frequency domain $`Z(\omega)`$, and models a single degree-of-freedom (SDOF) perforated plate.
* a radiation condition is required to truncate the computational domain. Here we use a PML written in cylindrical coordinates $`(x, r, \theta)`$.
* the other walls are perfectly reflecting, that is we use a homogeneous Neumann boundary condition.

There are two ways of imposing the input annular acoustic mode
* use the classical boundary integral, $`\partial u / \partial n = g`$, where $`g(x,r,\theta)`$ is the normal derivative of the modal solution.
* use an active PML: this is necessary when waves are expected to be back-scattered, for example when the acoustic lining is used.

For domain decomposition, the METIS partitioner is used. The automatic Chess partitioner (cuboid partitions) is under development.
Transmission conditions are set up by default to be rotated second order Taylor conditions.

## Installation

* Gmsh must be compiled with OpenCascade
* GmshFEM must be compiled with the Complex Bessel library
* MPI must be enabled
