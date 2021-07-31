cd build
cmake .. && make
echo "****************************"
echo " Run some unit tests "
echo "****************************"
./demo -ddm Chess -Nx 7 -Ny 5 -TC Pade
./demo -ddm Chess -Nx 3 -Ny 2 -TC Pade -Corner 0 -PML false
./demo -ddm Metis -nDom 4 -TC Taylor2 -PML false
./demo -ddm Metis -nDom 9 -TC Pade -Corner 0
