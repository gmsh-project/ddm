import bempp.api
import numpy as np
from bempp.api.linalg import gmres
from bempp.api.linalg import lu
from math import pi,cos,sin
import scipy.special as sp
from matplotlib import pyplot as plt
def pre(kout, elementsNode0, elementsNode1, elementsNode2, nodesCoordX, nodesCoordY, nodesCoordZ, Tp) :
    global lhs
    global grid_fun
    global p1_space
    global slp
    nodesCoord =[]
    nodesCoord.append(nodesCoordX)
    nodesCoord.append(nodesCoordY)
    nodesCoord.append(nodesCoordZ)
    elementsNode =[]
    elementsNode.append(elementsNode0)
    elementsNode.append(elementsNode1)
    elementsNode.append(elementsNode2)
    nodesCoord = np.array(nodesCoord)
    elementsNode = np.array(elementsNode)
    grid = bempp.api.grid.Grid(nodesCoord, elementsNode)
    #print("number of elements in surface mesh:", grid.number_of_elements)
    #print("number of vertices in surface mesh", grid.number_of_vertices)
    p1_space = bempp.api.function_space(grid, "P", 1)
    Id = bempp.api.operators.boundary.sparse.identity(p1_space, p1_space, p1_space)
    dlp = bempp.api.operators.boundary.helmholtz.double_layer(p1_space, p1_space, p1_space, kout)
    slp = bempp.api.operators.boundary.helmholtz.single_layer(p1_space, p1_space, p1_space, kout)
    @bempp.api.complex_callable
    def u_i(x, n, domain_index, result) : result[0] = np.exp(1j * kout * x[2])
    grid_fun = bempp.api.GridFunction(p1_space, fun = u_i)
    lhs = Tp * slp - 0.5 * Id + dlp
def solveIE(g_bem, solverType,physicalSourceForIE,artificialSourceForIE) :
    if physicalSourceForIE==True and artificialSourceForIE==True:
        g_inBemppForm = bempp.api.GridFunction(p1_space, coefficients = g_bem)
        rhs = - grid_fun + slp * g_inBemppForm
    if  physicalSourceForIE==True and artificialSourceForIE==False:
        g_inBemppForm = bempp.api.GridFunction(p1_space, coefficients = g_bem)
        rhs =  - grid_fun
    if  physicalSourceForIE==False and artificialSourceForIE==True:
        g_inBemppForm = bempp.api.GridFunction(p1_space, coefficients = g_bem)
        rhs =  slp * g_inBemppForm
    if (solverType == "gmres") :
        u_bem, info, it_count = gmres(lhs, rhs, return_iteration_count = True)
        #print("The integral equation was solved in {0} iterations".format(it_count))
    else :
        u_bem = lu(lhs, rhs)
    print("g",g_bem)
    print("u",u_bem.coefficients)
    return u_bem.coefficients


def _farField_bempp(u_bem,g_bem,Tp,number_of_angles,kout): #plane y=0
    grid_dirichlet_ext = bempp.api.GridFunction(p1_space, coefficients=u_bem)
    neumann_ext=np.array(g_bem)-Tp*np.array(u_bem)
    grid_neumann_ext = bempp.api.GridFunction(p1_space, coefficients=neumann_ext)
    h_theta_ser = (360.)/number_of_angles
    direction = np.zeros((3,1))
    champ_lointain = np.zeros((number_of_angles+1,1),dtype=np.complex)
    for i in range(0,int(number_of_angles+1)) :
      direction[0,0] = sin(((2.*pi)/360.)*h_theta_ser*i)
      direction[2,0] = cos(((2.*pi)/360.)*h_theta_ser*i)
      slp_far_field = bempp.api.operators.far_field.helmholtz.single_layer(p1_space,direction,kout)
      slp_far_field = slp_far_field * grid_neumann_ext
      dlp_far_field = bempp.api.operators.far_field.helmholtz.double_layer(p1_space,direction,kout)
      dlp_far_field = dlp_far_field * grid_dirichlet_ext
      champ_lointain[i,0] = -slp_far_field[0,0] + dlp_far_field[0,0]
    return 10*np.log10(4*pi*np.abs(champ_lointain)**2)

def _farField_exac(nbrOfterm,kint,kout,R,rho,number_of_angles):
    h_theta_ser = (360.)/number_of_angles
    champ_lointain = np.zeros((number_of_angles+1,1),dtype=np.complex)
    theta_ser = np.zeros((number_of_angles+1,1),dtype=np.complex)
    precomputed=np.zeros(nbrOfterm,dtype=np.complex)
    for l in range(nbrOfterm):
        precomputed[l]=(2*l+1)*(rho*kint*sp.spherical_jn(l,kout*R)*sp.spherical_jn(l,kint*R,True)-kout*sp.spherical_jn(l,kout*R,True)*sp.spherical_jn(l,kint*R))/(kout*(sp.spherical_jn(l,kout*R,True)+1j*sp.spherical_yn(l,kout*R,True))*sp.spherical_jn(l,kint*R)-kint*rho*(sp.spherical_jn(l,kout*R)+1j*sp.spherical_yn(l,kout*R))*sp.spherical_jn(l,kint*R,True))
    for i in range(0,int(number_of_angles+1)) :
      theta_ser[i,0] = h_theta_ser*i
      costeta=cos(((2.*pi)/360.)*h_theta_ser*i)
      for l in range(nbrOfterm):
          champ_lointain[i,0] =  champ_lointain[i,0]+precomputed[l]*sp.eval_legendre(l,costeta)
    return 10*np.log10(4*pi/(kout*kout)*np.abs(champ_lointain)**2),theta_ser

def plot_farField(nbrOfterm,kint,kout,R,rho,number_of_angles,u_bem,g_bem,Tp):
    plt.rcParams['figure.figsize'] = (10, 8) # Resize the figure
    bistatic_SCS_computed= _farField_bempp(u_bem,g_bem,Tp,number_of_angles,kout)
    bistatic_SCS_exact,theta_ser=_farField_exac(nbrOfterm,kint,kout,R,rho,number_of_angles)
    plt.plot(theta_ser, bistatic_SCS_computed,"+",label="bempp")
    plt.plot(theta_ser, bistatic_SCS_exact,"r",label="exact")
    plt.title("Bistatic SCS [dB]")
    _ = plt.xlabel('Angle (Degrees)')
    plt.legend()
    plt.show()
