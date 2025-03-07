cd ~/Source/ddm/build
sudo make install
cd ~/Source/ddm/tutorials/helmholtz/waveguide/build
rm ./u*
make
./tuto -nDom 600 -L 25 -magma 1 -gpumres 1 -log_view :perfs.txt -saveSolution 1
