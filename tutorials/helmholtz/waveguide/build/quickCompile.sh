clear
cd ~/Source/fem/build
sudo make install -j 16
cd ~/Source/ddm/build
sudo make install -j 16
cd ~/Source/ddm/tutorials/helmholtz/waveguide/build
rm ./u*
make
./tuto -nDom 600 -L 50 -magma 1 -gpumres 1 -log_view_gpu_time -use_gpu_aware_mpi 1 -log_view :perfs.txt -saveSolution 1 #-start_in_debugger
# 2.06GB -> 2.35 GB : +300MO pour 600 iterations ?
