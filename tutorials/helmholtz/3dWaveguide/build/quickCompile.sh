set -e

echo $CPATH

cd ~/Source/fem/build
sudo make install -j 16
cd ~/Source/ddm/build
sudo make install -j 16
cd ~/Source/ddm/tutorials/helmholtz/3dWaveguide/build
#rm ./crustal* || true
make
rm -f ./log.txt || true
rm -f *.msh || true
clear
./tuto -lc 0.07 -nDom 400 -Lx 1.0 -Ly 1.0 -Lz 10.0 -backend "magmaschur" -iopath "" -order 1 -use_gpu_aware_mpi 1 -fullmesh 1 -log_view_gpu_time -log_view :perfs.txt -ksp_gmres_restart 80 | tee log.txt
# heaptrack
# gdb -ex run --args
