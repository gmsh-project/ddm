cd build
cmake .. && make
echo "****************************"
echo " Run some unit tests "
echo "****************************"
./demo -ddm Chess -Nx 7 -Ny 5 -Transmission Pade -Corner 0
./demo -ddm Chess -Nx 3 -Ny 3 -Transmission Pade -Corner 1 -PML false
./demo -ddm Metis -nDom 4 -Transmission Taylor2 -PML false
./demo -ddm Metis -nDom 9 -Transmission Pade

# issues/remarks :
# - Metis partition with a high "ElemOrder" shows lack of converge towards the analytic solution
# TO DO :
# - HABC cross point treatment
