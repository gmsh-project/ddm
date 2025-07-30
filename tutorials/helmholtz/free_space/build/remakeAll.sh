set -e
cd ~/Source/fem/build
sudo rm -i -r -f ~/Source/fem/build/*
cmake ./.. -DENABLE_MPI=ON -DENABLE_OPENMP=ON -DENABLE_BESSEL=ON -DCMAKE_BUILD_TYPE=Debug -DENABLE_DDMGPU=ON -DThrust_DIR=/usr/local/cuda/targets/x86_64-linux/lib/cmake/thrust
make
sudo make install -j 16
cd ~/Source/ddm/build
sudo rm -i -r -f ~/Source/ddm/build/*
cmake ./.. -DENABLE_MPI=ON -DENABLE_OPENMP=ON -DENABLE_BESSEL=ON -DCMAKE_BUILD_TYPE=Debug -DENABLE_MAGMA=ON
make
sudo make install -j 16
cd ~/Source/ddm/tutorials/helmholtz/free_space/build
rm ./u* || true
rm Makefile || true
rm CMakeCache.txt || true
rm -r CMakeFiles || true
rm cmake_install.cmake || true
cmake ./.. -DCMAKE_BUILD_TYPE=Debug
make -j 16
