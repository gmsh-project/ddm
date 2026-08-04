set -e

# cd ~/Source/fem/build
# sudo rm -i -r -f ~/Source/fem/build/*
# cmake ./.. -DENABLE_MPI=ON -DENABLE_OPENMP=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_DDMGPU=ON #-DThrust_DIR=/usr/local/cuda/targets/x86_64-linux/lib/cmake/thrust
# make
# sudo make install -j 16
# 
# cd ~/Source/ddm/build
# sudo rm -i -r -f ~/Source/ddm/build/*
# cmake ./.. -DENABLE_MPI=ON -DENABLE_OPENMP=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_MAGMA=ON -DENABLE_CUDSS=ON -DENABLE_SUPERLUDIST=ON -DENABLE_GINKGO=OFF
# make
# sudo make install -j 16

cd ~/Source/ddm/tutorials/helmholtz/waveguide/build
rm ./u* || true
rm Makefile || true
rm CMakeCache.txt || true
rm -r CMakeFiles || true
rm cmake_install.cmake || true
cmake ./.. -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_OPENMP=ON
make -j 16
