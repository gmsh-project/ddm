set -e

cd ~/Source/fem/build
sudo make install -j 16
cd ~/Source/ddm/build
sudo make install -j 16
cd ~/Source/ddm/tutorials/helmholtz/3dCube/build
rm ./crustal* || true
make
rm -f ./log.txt || true
clear
./tuto -lc 0.1 -nDom 100 -magma 1 -gpumres 1 -use_gpu_aware_mpi 1 -sparseMult 1 -log_view_gpu_time-log_view :perfs.txt -saveSolution 1 -ksp_gmres_restart 20 | tee log.txt
# heaptrack
# gdb -ex run --args
