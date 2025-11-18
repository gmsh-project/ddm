*set -e

cd ~/Source/fem/build
sudo make install -j 16
cd ~/Source/ddm/build
sudo make install -j 16
cd ~/Source/ddm/tutorials/helmholtz/waveguide/build
rm ./*.msh || true
rm ./u* || true
make
rm -f ./log.txt || true
clear
./tuto -nDom 6 -L 1.0 -backend "magma" -log_view_gpu_time -use_gpu_aware_mpi 1 -log_view :perfs.txt -order 1 -ksp_gmres_restart 5000  | tee log.txt
# heaptrack
# gdb -ex run --args
