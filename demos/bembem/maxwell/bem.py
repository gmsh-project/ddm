import bempp.api
import numpy as np
import scipy.special as sp
from matplotlib import pyplot as plt
from math import sqrt
from math import cos , sin ,acos,pi

def _getEdgeSize(v1,v2):
    return sqrt((v1[0]-v2[0])**2+(v1[1]-v2[1])**2+(v1[2]-v2[2])**2)

def preInt(k, elementsNode0, elementsNode1, elementsNode2, nodesCoordX, nodesCoordY, nodesCoordZ, Zm,Zp,localMultiplersGMSH) :
    global Rmatrix
    global Imatrix
    global Matrixlhsint
    global edgeList
    global PrHdivBemToGMSH
    global div_space
    global curl_space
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
    div_space = bempp.api.function_space(grid, "RWG", 0)
    curl_space = bempp.api.function_space(grid, "SNC", 0)
    elec = bempp.api.operators.boundary.maxwell.electric_field(
    div_space, div_space, curl_space, k)
    I = bempp.api.operators.boundary.sparse.identity(
    div_space, div_space, div_space)
    R=bempp.api.operators.boundary.sparse.identity(
    div_space, div_space,curl_space)
    magn=bempp.api.operators.boundary.maxwell.magnetic_field(
    div_space, div_space, curl_space, k)
    Rmatrix=R.weak_form().A.toarray()
    Imatrix=I.weak_form().A.toarray()
    Matrixlhsint=np.block([[Imatrix/(2*Zp)+elec.weak_form().A/Zm,-magn.weak_form().A],[magn.weak_form().A/Zp,Imatrix/2.+Zm/Zp*elec.weak_form().A]])
    """
    print("****************************")
    print("**********Warnings!********")
    print("****************************")
    print("outward normal vector")
    print("local Orientation is the same for gmsh and bempp")
    """
    numberOfEdges=grid.number_of_edges
    edgeList=[]
    PrHdivBemToGMSH=np.zeros(numberOfEdges)
    matchingEdgeLocalBemppTogmsh=[0,2,1]
    """
    print("e0bempp=e0GMSH; e1bempp=e2GMSH")
    print("it only works beacause the order of the elements is the same in gmsh and bempp (+same local numbering of vertices)")
    print("numDof==numEdges")
    """
    for i in range(numberOfEdges):#numDof==numEdges
        v1=grid.edges[:,i][0]
        v2=grid.edges[:,i][1]
        idElement=div_space.global2local[i][0][0]
        idEdgeLoca=div_space.global2local[i][0][1]
        matchingOrientation=1
        if localMultiplersGMSH[idElement*3+matchingEdgeLocalBemppTogmsh[idEdgeLoca]]!=div_space.local_multipliers[idElement][idEdgeLoca] :
           matchingOrientation=-1
        PrHdivBemToGMSH[i]=matchingOrientation*2./_getEdgeSize(nodesCoord[:,v1],nodesCoord[:,v2])# *2 because in Hcurl0 functions in gmsh, the is a factor of two (see HierarchicalBasisHcurlTri.cpp in gmsh)
        edgeList.append(v1)
        edgeList.append(v2)

def preExt(ke, elementsNode0, elementsNode1, elementsNode2, nodesCoordX, nodesCoordY, nodesCoordZ, Zm,Zp,localMultiplersGMSH) :
    global trace_Einc
    global trace_Hinc
    global Rmatrix
    global Imatrix
    global Matrixlhsext
    global edgeList
    global PrHdivBemToGMSH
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
    div_space = bempp.api.function_space(grid, "RWG", 0)
    curl_space = bempp.api.function_space(grid, "SNC", 0)
    elec = bempp.api.operators.boundary.maxwell.electric_field(
    div_space, div_space, curl_space, ke)
    I = bempp.api.operators.boundary.sparse.identity(
    div_space, div_space, div_space)
    R=bempp.api.operators.boundary.sparse.identity(
    div_space, div_space,curl_space)
    magn=bempp.api.operators.boundary.maxwell.magnetic_field(
    div_space, div_space, curl_space, ke)

    direction= np.array([0,0,1.])
    polarization= np.array([1.,0,0])
    @bempp.api.complex_callable
    def tangential_trace_einc(x, n, domain_index, result):
        incident_field = polarization*np.exp(1j *ke* np.dot(x, direction))
        result[:] = np.cross(incident_field, n)
    @bempp.api.complex_callable
    def tangential_trace_hinc(x, n, domain_index, result):
        value = np.cross(direction, polarization) * np.exp(1j * ke * np.dot(x, direction))/Zp
        result[:] =np.cross(value, n)
    trace_Einc = bempp.api.GridFunction(div_space, fun=tangential_trace_einc,dual_space=curl_space)
    trace_Hinc = bempp.api.GridFunction(div_space, fun=tangential_trace_hinc,dual_space=curl_space)
    Rmatrix=R.weak_form().A.toarray()
    Imatrix=I.weak_form().A.toarray()
    Matrixlhsext=np.block([[Imatrix/(2*Zm)+elec.weak_form().A/Zp,-magn.weak_form().A],[magn.weak_form().A/Zm,Imatrix/2.+Zp/Zm*elec.weak_form().A]])
    """
    print("****************************")
    print("**********Warnings!********")
    print("****************************")
    print("outward normal vector")
    print("local Orientation is the same for gmsh and bempp")
    """
    numberOfEdges=grid.number_of_edges
    edgeList=[]
    PrHdivBemToGMSH=np.zeros(numberOfEdges)
    matchingEdgeLocalBemppTogmsh=[0,2,1]
    """
    print("e0bempp=e0GMSH; e1bempp=e2GMSH")
    print("it only works beacause the order of the elements is the same in gmsh and bempp (+same local numbering of vertices)")
    print("numDof==numEdges")
    """
    for i in range(numberOfEdges):#numDof==numEdges
        v1=grid.edges[:,i][0]
        v2=grid.edges[:,i][1]
        idElement=div_space.global2local[i][0][0]
        idEdgeLoca=div_space.global2local[i][0][1]
        matchingOrientation=1
        if localMultiplersGMSH[idElement*3+matchingEdgeLocalBemppTogmsh[idEdgeLoca]]!=div_space.local_multipliers[idElement][idEdgeLoca] :
           matchingOrientation=-1
        PrHdivBemToGMSH[i]=matchingOrientation*2./_getEdgeSize(nodesCoord[:,v1],nodesCoord[:,v2])# *2 because in Hcurl0 functions in gmsh, the is a factor of two (see HierarchicalBasisHcurlTri.cpp in gmsh)
        edgeList.append(v1)
        edgeList.append(v2)

def getEdgeNodesInBemDofOrder():
    return edgeList

def getChangeOfBasisVector():
    return PrHdivBemToGMSH

def clearGlobalVariable():
    global edgeList
    global PrHdivBemToGMSH
    del edgeList
    del PrHdivBemToGMSH


def solveIEext(g_bem,physicalSourceForIE,artificialSourceForIE,Zm,transmissionOpEval) :
    #print("gp_bem ",g_bem)
    if physicalSourceForIE==True and artificialSourceForIE==True:
        rhs=np.array(np.concatenate((0.5*np.dot(Rmatrix,g_bem)-trace_Hinc.projections(),0.5*np.dot(Imatrix,g_bem)+1./Zm*trace_Einc.projections())))
    if  physicalSourceForIE==True and artificialSourceForIE==False:
        rhs =np.array(np.concatenate((-trace_Hinc.projections(),1./Zm*trace_Einc.projections())))
    if  physicalSourceForIE==False and artificialSourceForIE==True:
        rhs =np.array(np.concatenate((0.5*np.dot(Rmatrix,g_bem),0.5*np.dot(Imatrix,g_bem))))
    x=np.linalg.solve(Matrixlhsext,rhs)
    if transmissionOpEval ==True :
        return x[0:int(len(x)/2)]
    else :
        return x[int(len(x)/2):len(x)]




def solveIEint(g_bem,transmissionOpEval) :
    rhs =0.5*np.array(np.concatenate((-np.dot(Rmatrix,g_bem),np.dot(Imatrix,g_bem))))
    x=np.linalg.solve(Matrixlhsint,rhs)
    if transmissionOpEval == True  :
        return x[0:int(len(x)/2)]
    else :
        return x[int(len(x)/2):len(x)]


def _farField_bempp(g_bem,Zm,number_of_angles,ke,Zp): #plane y=0
    rhs=np.array(np.concatenate((0.5*np.dot(Rmatrix,g_bem)-trace_Hinc.projections(),0.5*np.dot(Imatrix,g_bem)+1./Zm*trace_Einc.projections())))
    MandJ=np.linalg.solve(Matrixlhsext,rhs)
    M=bempp.api.GridFunction(div_space, coefficients=MandJ[0:int(len(MandJ)/2)],dual_space=curl_space)
    J=bempp.api.GridFunction(div_space, coefficients=MandJ[int(len(MandJ)/2):len(MandJ)],dual_space=curl_space)
    h_theta_ser = (360.)/number_of_angles
    direction = np.zeros((3,1))
    theta_ser = np.zeros((number_of_angles+1,1),dtype=np.complex)
    far_field = np.zeros((number_of_angles+1,1),dtype=np.complex)
    for i in range(0,int(number_of_angles+1)) :
      theta_ser[i,0] = h_theta_ser*i
      direction[0,0] = sin(((2.*pi)/360.)*h_theta_ser*i)
      direction[2,0] = cos(((2.*pi)/360.)*h_theta_ser*i)
      electric_far = bempp.api.operators.far_field.maxwell.electric_field(div_space, direction, ke)
      magnetic_far = bempp.api.operators.far_field.maxwell.magnetic_field(div_space, direction, ke)
      far_field_direction=-magnetic_far * M-Zp*electric_far *M
      far_field[i][0]=np.abs(far_field_direction[0][0])*np.abs(far_field_direction[0][0])+np.abs(far_field_direction[1][0])*np.abs(far_field_direction[1][0])+np.abs(far_field_direction[2][0])*np.abs(far_field_direction[2][0])
    bistatic_SCS_computed=10 * np.log10(4 * np.pi *far_field)
    return bistatic_SCS_computed,theta_ser





def plot_farField(g_bem,Zm,number_of_angles,ke,Zp):
    plt.rcParams['figure.figsize'] = (10, 8) # Resize the figure
    bistatic_SCS_computed,theta_ser= _farField_bempp(g_bem,Zm,number_of_angles,ke,Zp)
    plt.plot(theta_ser, bistatic_SCS_computed,"+",label="bempp")
    plt.title("Bistatic SCS [dB]")
    _ = plt.xlabel('Angle (Degrees)')
    plt.legend()
    plt.show()
