cd build
cmake .. && make

echo "****************************"
echo " Variable transverse density "
echo "****************************"
./example -runcase 1 -Transmission Taylor0 -nDom 8
./example -runcase 1 -Transmission Pade -nDom 8
./example -runcase 1 -Transmission Pade-varY -nDom 8

echo "****************************"
echo " Longitudinal variable speed of sound "
echo "****************************"
./example -runcase 5 -Transmission Taylor2 -nDom 6 -wallType Dirichlet
./example -runcase 5 -Transmission Pade -nDom 6 -padeOrder 5 -wallType Dirichlet
./example -runcase 5 -Transmission Pade-varX -nDom 6 -padeOrder 5 -wallType Dirichlet

echo "****************************"
echo " Transverse variable speed of sound "
echo "****************************"
./example -runcase 2 -Transmission Pade-varY -nDom 5 -padeOrder 12 -alpha -1.5
./example -runcase 3 -Transmission Pade-varY -nDom 5 -padeOrder 12 -alpha -1.5
./example -runcase 4 -Transmission Pade-varY -nDom 5 -padeOrder 12 -alpha -1.5
