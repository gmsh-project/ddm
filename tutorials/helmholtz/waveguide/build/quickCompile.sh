set -e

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

export OMP_NUM_THREADS=1
gdb -ex run --args ./tuto -nDom 3 -L 0.1  -backend "magmaschur" -log_view_gpu_time -use_gpu_aware_mpi 0 -log_view :perfs.txt -order 1 -ksp_gmres_restart 5000  | tee log.txt
# heaptrack
# gdb -ex run --args
