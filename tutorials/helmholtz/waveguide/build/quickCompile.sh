set -e

cd ~/Source/fem/build
sudo make install -j 16
cd ~/Source/ddm/build
sudo make install -j 16
cd ~/Source/ddm/tutorials/helmholtz/waveguide/build
rm ./u* || true
make
rm -f ./log.txt || true
clear
./tuto -nDom 3 -L 100 -lc 0.042 -magma 0 -gpumres 0 -log_view_gpu_time -use_gpu_aware_mpi 0 -log_view :perfs.txt -saveSolution 1 -sparseMult 0 -vbatch 0 -order 5 -ksp_gmres_restart 20 | tee log.txt
# heaptrack
# gdb -ex run --args
