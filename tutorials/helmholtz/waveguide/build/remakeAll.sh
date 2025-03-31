cd ~/Source/fem/build
rm -r -f ./*
cmake ./.. -DENABLE_MPI=ON -DENABLE_OPENMP=OFF -DENABLE_BESSEL=ON -DCMAKE_BUILD_TYPE=Release -DENABLE_DDMGPU=ON -DThrust_DIR=/usr/local/cuda/targets/x86_64-linux/lib/cmake/thrust -DTHRUST_DEVICE_BACKEND=THRUST_DEVICE_BACKEND_OMP
make
sudo make install -j 16
cd ~/Source/ddm/build
rm -r -f ./*
cmake ./.. -DENABLE_MPI=ON -DENABLE_BESSEL=ON -DCMAKE_BUILD_TYPE=Release -DENABLE_MAGMA=ON
make
sudo make install -j 16
cd ~/Source/ddm/tutorials/helmholtz/waveguide/build
rm ./u*
rm Makefile
rm CMakeCache.txt
rm -r CMakeFiles
rm cmake_install.cmake
cmake ./.. -DCMAKE_BUILD_TYPE=Release
make -j 16