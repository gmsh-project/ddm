import bempp.api
import numpy as np
from bempp.api.linalg import gmres
from bempp.api.linalg import lu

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
    #rhs;
    print("###################",g_bem)
    if physicalSourceForIE==True and artificialSourceForIE==True:
        g_inBemppForm = bempp.api.GridFunction(p1_space, coefficients = g_bem)
        rhs = - grid_fun + slp * g_inBemppForm
    if  physicalSourceForIE==True and artificialSourceForIE==False:
        g_inBemppForm = bempp.api.GridFunction(p1_space, coefficients = g_bem)
        rhs =  - grid_fun
    if  physicalSourceForIE==False and artificialSourceForIE==True:
        g_inBemppForm = bempp.api.GridFunction(p1_space, coefficients = g_bem)
        rhs =  slp * g_inBemppForm
    print("======>physicalSource ",physicalSourceForIE,artificialSourceForIE)
    if (solverType == "gmres") :
        u_bem, info, it_count = gmres(lhs, rhs, return_iteration_count = True)
        print("The integral equation was solved in {0} iterations".format(it_count))
    else :
        u_bem = lu(lhs, rhs)
    print("bem solved: ",u_bem.coefficients)
    return u_bem.coefficients
