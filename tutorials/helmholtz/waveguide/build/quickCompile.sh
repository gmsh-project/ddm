cd ~/Source/ddm/build
sudo make install
cd ~/Source/ddm/tutorials/helmholtz/waveguide/build
rm ./u*
make
./tuto -nDom 300 -L 25 -magma 1 -gpumres 1 -vec_type mpicuda -mat_type mpiaijcusparse -use_gpu_aware_mpi 1 -log_view :FullGPUMRES60050.txt -saveSolution 0
# 2.06GB -> 2.35 GB : +300MO pour 600 iterations ?
