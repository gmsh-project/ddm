set -e

cd ~/Source/fem/build
#cmake ./.. -DENABLE_MPI=ON -DENABLE_OPENMP=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_DDMGPU=ON -DThrust_DIR=/usr/local/cuda/targets/x86_64-linux/lib/cmake/thrust
sudo make install -j 16

cd ~/Source/ddm/build
#cmake ./.. -DENABLE_MPI=ON -DENABLE_OPENMP=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo -DENABLE_MAGMA=ON -DENABLE_CUDSS=ON -DENABLE_SUPERLUDIST=ON -DENABLE_GINKGO=OFF
sudo make install -j 16

cd ~/Source/ddm/tutorials/helmholtz/3dCube/build
#cmake ./.. -DCMAKE_BUILD_TYPE=RelWithDebInfo
#rm ./crustal* || true
make
rm -f ./log.txt || true
#rm -f *.msh || true
clear
export OMP_NUM_THREADS=16
lx=1.00
#./tuto -nDom 600 -lc 0.1 -Lx 1.3 -Ly 1.3 -Lz 1.3 -backend "magma" -iopath "" -order 4
#nsys profile -t nvtx,cuda,osrt -o MAGMASCHUR --gpu-metrics-devices=all --stats=true --force-overwrite true 
export OMPI_MCA_memory=^patcher
export ASAN_OPTIONS=protect_shadow_gap=0
#export GMSHDDM_CUDSS_HYBRID=1
nsys profile -t nvtx,cuda -o MAGMASCHUR --force-overwrite true ./tuto -nDom 600 -lc 0.1 -Lx 1.3 -Ly 1.3 -Lz 1.3 -backend "magmaschurbatch" -iopath "" -order 4 -use_gpu_aware_mpi 0 -fullmesh 1 -ksp_gmres_restart 80 -ksp_type "gmres"
#ncu -f --set full --section WorkloadDistribution --profile-from-start off -o rapport_roofline_cudss_test 
#-ksp_hpddm_precision "double"
#./tuto -nDom 50 -lc 0.1 -Lx 1.3 -Ly 1.3 -Lz 1.3 -backend "cudss" -iopath "" -order 4 -use_gpu_aware_mpi 1 -fullmesh 1 -log_view_gpu_time -log_view :perfs.txt -ksp_gmres_restart 80 | tee log.txt
# heaptrack
# gdb -ex run --args
