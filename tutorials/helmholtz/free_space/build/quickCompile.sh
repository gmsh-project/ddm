set -e
clear
cd ~/Source/fem/build
sudo make install -j 16
cd ~/Source/ddm/build
sudo make install -j 16
cd ~/Source/ddm/tutorials/helmholtz/free_space/build
rm ./u* || true
make
rm -f ./log.txt || true
./tuto -nDom 10 -L 1 -magma 1 -gpumres 1 -log_view_gpu_time -use_gpu_aware_mpi 1 -log_view :perfs.txt -saveSolution 1 -sparseMult 1 -order 1 | tee log.txt
# heaptrack
# gdb -ex run --args
