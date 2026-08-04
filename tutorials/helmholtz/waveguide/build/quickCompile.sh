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
export OMPI_MCA_memory=^patcher
export ASAN_OPTIONS=protect_shadow_gap=0
./tuto -nDom 12 -L 0.5  -backend "magmaschurbatch" -log_view_gpu_time -use_gpu_aware_mpi 0 -log_view :perfs.txt -order 2 -ksp_gmres_restart 5000  | tee log.txt
# heaptrack
# gdb -ex run --args
