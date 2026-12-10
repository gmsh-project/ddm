set -e

cd ~/Source/fem/build
sudo rm -i -r -f ~/Source/fem/build/*
cmake ./.. -DENABLE_MPI=ON -DENABLE_OPENMP=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
make
sudo make install -j 16

cd ~/Source/ddm/build
sudo rm -i -r -f ~/Source/ddm/build/*
cmake ./.. -DENABLE_MPI=ON -DENABLE_OPENMP=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_MAGMA=ON -DENABLE_CUDSS=ON
make
sudo make install -j 16

cd ~/Source/ddm/tutorials/helmholtz/3dWaveguide/build
rm ./u* || true
rm Makefile || true
rm CMakeCache.txt || true
rm -r CMakeFiles || true
rm cmake_install.cmake || true
cmake ./.. -DCMAKE_BUILD_TYPE=RelWithDebInfo
make -j 16
