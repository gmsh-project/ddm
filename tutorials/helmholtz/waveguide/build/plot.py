import matplotlib.pyplot as plt
import os
import re
import numpy as np

# Data for plotting
directory = "./"
restartValues = [10,50,100,500,1000]
#KspSolve, GMRESOrth, LocalSolve
values2000 = [[1.0364e+02, 8.6194e+01, 8.1669e+01, 1.1756e+02, 1.8525e+02],[4.7749e+00, 1.0342e+01, 1.5663e+01, 5.8826e+01, 1.2279e+02],[8.8980e+01, 6.8512e+01, 5.9486e+01, 5.1664e+01, 5.4342e+01]]
values3000 = [[1.5070e+02, 1.2371e+02, 1.1937e+02, 1.8022e+02, 2.7514e+02],[7.9830e+00, 1.7157e+01, 2.6475e+01, 9.9137e+01, 1.9356e+02],[1.2601e+02, 9.4780e+01, 8.2482e+01, 7.0740e+01, 6.9936e+01]]
values4000 = [[2.5889e+02, 2.0908e+02, 2.0320e+02, 2.8451e+02, 4.2239e+02],[1.1142e+01, 2.4399e+01, 3.8197e+01, 1.4303e+02, 2.8036e+02],[2.2446e+02, 1.6776e+02, 1.5012e+02, 1.2712e+02, 1.2706e+02]]
values4000_4 = [[1.7525e+02, 1.4454e+02, 1.4354e+02, 2.1594e+02, 3.3062e+02],[9.9899e+00, 2.0891e+01, 3.2654e+01, 1.2122e+02, 2.3559e+02],[1.4222e+02, 1.0671e+02, 9.5735e+01, 8.1589e+01, 8.1324e+01]]
#Can I do that ?
listOfValues = [np.array(values2000).T, np.array(values3000).T, np.array(values4000).T, np.array(values4000_4).T]

for i in range(0, len(listOfValues)):
    # Plot flops
    fig, ax = plt.subplots()

    ax.plot(restartValues, listOfValues[i])
    ax.set(xlabel='Restart value', ylabel='Execution Time (s)', title="Restart value vs Execution Time - N = " + str((i+2)*1000))

    ax.legend(["KSPSolve", "GMRESOrth", "LocalSolve"])
    ax.grid()
    fig.savefig(str((i+2)*1000) + ".png", dpi=300)
    plt.close(fig)

# Same plot but for 4000 with multiple num of processes
restartValues = [1,2,3,4,8]
values = [[3.3595e+02, 2.0320e+02, 1.5604e+02, 1.4305e+02, 1.0939e+02],[5.1213e+01, 3.8197e+01, 3.4772e+01, 3.2205e+01, 2.8870e+01],[2.7342e+02, 1.5012e+02, 1.0614e+02, 9.5539e+01, 5.7145e+01], [3.3514e-01, 1.8318e+00, 3.1078e+00, 3.2710e+00, 3.1404e+00], [3.5179e+02, 1.8129e+02, 1.2987e+02, 1.0743e+02, 5.4488e+01]]


fig, ax = plt.subplots()

ax.plot(restartValues, np.array(values).T)
ax.set(xlabel='Num threads', ylabel='Execution Time (s)', title="Num Threads vs Execution Time - N = " + str((i+2)))

ax.legend(["KSPSolve", "GMRESOrth", "LocalSolve", "Scatter", "DDM Prepro"])
ax.grid()
fig.savefig(str((i+2)) + ".png", dpi=300)
plt.close(fig)