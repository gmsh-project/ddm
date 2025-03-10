cd ~/Source/fem/build
rm -r -f ./*
cmake ./.. -DENABLE_MPI=ON -DENABLE_BESSEL=ON -DCMAKE_BUILD_TYPE=Release -DENABLE_MAGMA=ON
make
sudo make install
cd ~/Source/ddm/build
rm -r -f ./*
cmake ./.. -DENABLE_MPI=ON -DENABLE_BESSEL=ON -DCMAKE_BUILD_TYPE=Release -DENABLE_MAGMA=ON
make
sudo make install
cd ~/Source/ddm/tutorials/helmholtz/waveguide/build
rm ./u*
rm Makefile
rm CMakeCache.txt
rm -r CMakeFiles
rm cmake_install.cmake
cmake ./..
make