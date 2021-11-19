cd build
cmake .. && make
echo "****************************"
echo " Run some unit tests "
echo "****************************"
./example -ddm Chess -Nx 7 -Ny 5 -Transmission Pade -Corner 0
./example -ddm Chess -Nx 7 -Ny 5 -Transmission Pade -Corner 1
./example -ddm Metis -nDom 4 -Transmission Taylor2 -PML false
./example -ddm Metis -nDom 6 -Transmission Pade

# issues/remarks :
# - Metis partition with a high-order mesh shows lack of converge towards the analytic solution
# TO DO :
# - HABC cross point treatment
