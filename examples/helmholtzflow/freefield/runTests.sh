cd build
      cmake..&&make

        echo "****************************" echo " zeroth order TC " echo "****************************"
          ./
    demo -
  transmission T0 - alpha 0 - M 0.8 echo "****************************" echo " zeroth order TC with rotation " echo "****************************"./ demo - transmission T0 - alpha - 1 - M 0.8 echo "****************************" echo " second order TC with rotation " echo "****************************"./ demo - transmission T2 - alpha - 1 - M 0.8 echo "****************************" echo " Pade TC with rotation " echo "****************************"./ demo - transmission Pade - padeOrder 4 - alpha - 1 - M 0.8
