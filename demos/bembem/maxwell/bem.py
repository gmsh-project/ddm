import gmsh
import bempp.api
import numpy as np
import scipy.special as sp
from matplotlib import pyplot as plt
from math import sqrt
from math import cos , sin ,acos,pi
from scipy.linalg import lu_solve, lu_factor
def _getEdgeSize(v1,v2):
    return sqrt((v1[0]-v2[0])**2+(v1[1]-v2[1])**2+(v1[2]-v2[2])**2)

def preInt(k, elementsNode0, elementsNode1, elementsNode2, nodesCoordX, nodesCoordY, nodesCoordZ, Zi,Ze,ElementTag,mapBemppToGmsh) :
    global Rmatrix
    global Imatrix
    global Matrixlhsint
    global edgeNum
    global PrHdivBemToGMSH
    global luInt
    global pivInt
    nodesCoord =[]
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
    print("Info	: Number of elements in surface mesh:", grid.number_of_elements)
    print("Info	: Number of vertices in surface mesh", grid.number_of_vertices)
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
    Matrixlhsint=np.block([[Imatrix/(2*Ze)+elec.weak_form().A/Zi,-magn.weak_form().A],[magn.weak_form().A/Ze,Imatrix/2.+Zi/Ze*elec.weak_form().A]])
    print("Info	: End assemble Matrixlhs")
    luInt, pivInt = lu_factor(Matrixlhsint)
    print("Info	: Size Bem System",Matrixlhsint.shape)
    #Local Orientation is the same for gmsh and bempp
    # e0bempp=e0GMSH; e1bempp=e2GMSH
    #The order of the elements is the same in gmsh and bempp (+same local numbering of vertices
    # with bempp, numDof==numEdges
    numberOfEdges=grid.number_of_edges
    edgeList=[]
    PrHdivBemToGMSH=np.zeros(numberOfEdges)
    matchingEdgeLocalBemppTogmsh=[0,2,1]
    elementTagEdge=[]
    for i in range(numberOfEdges):#numDof==numEdges
        v1=grid.edges[:,i][0]
        v2=grid.edges[:,i][1]
        edgeList.append(mapBemppToGmsh[v1])
        edgeList.append(mapBemppToGmsh[v2])
        elementTagEdge.append(ElementTag[div_space.global2local[i][0][0]])
    edgeNum,localMultiplersGMSH=gmsh.model.mesh.getLocalMultipliersForHcurl0(  edgeList,elementTagEdge)
    for i in range(numberOfEdges):#numDof==numEdges
        v1=grid.edges[:,i][0]
        v2=grid.edges[:,i][1]
        idElement=div_space.global2local[i][0][0]
        idEdgeLoca=div_space.global2local[i][0][1]
        matchingOrientation=1
        if localMultiplersGMSH[i]!=div_space.local_multipliers[idElement][idEdgeLoca] :
           matchingOrientation=-1
        PrHdivBemToGMSH[i]=matchingOrientation*2./_getEdgeSize(nodesCoord[:,v1],nodesCoord[:,v2])# *2 because in Hcurl0 functions in gmsh, the is a factor of two (see HierarchicalBasisHcurlTri.cpp in gmsh)


def preExt(ke, elementsNode0, elementsNode1, elementsNode2, nodesCoordX, nodesCoordY, nodesCoordZ, Zi,Ze,ElementTag,mapBemppToGmsh) :
    global trace_Einc
    global trace_Hinc
    global Rmatrix
    global Imatrix
    global luExt
    global pivExt
    global edgeNum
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
    print("Info	: Number of elements in surface mesh:", grid.number_of_elements)
    print("Info	: Number of vertices in surface mesh", grid.number_of_vertices)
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
        value = np.cross(direction, polarization) * np.exp(1j * ke * np.dot(x, direction))/Ze
        result[:] =np.cross(value, n)
    trace_Einc = bempp.api.GridFunction(div_space, fun=tangential_trace_einc,dual_space=curl_space)
    trace_Hinc = bempp.api.GridFunction(div_space, fun=tangential_trace_hinc,dual_space=curl_space)
    Rmatrix=R.weak_form().A.toarray()
    Imatrix=I.weak_form().A.toarray()
    Matrixlhsext=np.block([[Imatrix/(2*Zi)+elec.weak_form().A/Ze,-magn.weak_form().A],[magn.weak_form().A/Zi,Imatrix/2.+Ze/Zi*elec.weak_form().A]])
    print("Info	: End assemble Matrixlhs")
    luExt, pivExt = lu_factor(Matrixlhsext)
    print("Info	: Size Bem System",Matrixlhsext.shape)
    #Local Orientation is the same for gmsh and bempp
    # e0bempp=e0GMSH; e1bempp=e2GMSH
    #The order of the elements is the same in gmsh and bempp (+same local numbering of vertices
    # with bempp, numDof==numEdges
    numberOfEdges=grid.number_of_edges
    edgeList=[]
    PrHdivBemToGMSH=np.zeros(numberOfEdges)
    matchingEdgeLocalBemppTogmsh=[0,2,1]
    elementTagEdge=[]
    for i in range(numberOfEdges):#numDof==numEdges
        v1=grid.edges[:,i][0]
        v2=grid.edges[:,i][1]
        edgeList.append(mapBemppToGmsh[v1])
        edgeList.append(mapBemppToGmsh[v2])
        elementTagEdge.append(ElementTag[div_space.global2local[i][0][0]])
    edgeNum,localMultiplersGMSH=gmsh.model.mesh.getLocalMultipliersForHcurl0(  edgeList,elementTagEdge)
    for i in range(numberOfEdges):#numDof==numEdges
        v1=grid.edges[:,i][0]
        v2=grid.edges[:,i][1]
        idElement=div_space.global2local[i][0][0]
        idEdgeLoca=div_space.global2local[i][0][1]
        matchingOrientation=1
        if localMultiplersGMSH[i]!=div_space.local_multipliers[idElement][idEdgeLoca] :
           matchingOrientation=-1
        PrHdivBemToGMSH[i]=matchingOrientation*2./_getEdgeSize(nodesCoord[:,v1],nodesCoord[:,v2])# *2 because in Hcurl0 functions in gmsh, the is a factor of two (see HierarchicalBasisHcurlTri.cpp in gmsh)


def getEdgeNumInBemDofOrder():
    return edgeNum

def getChangeOfBasisVector():
    return PrHdivBemToGMSH

def clearGlobalVariable():
    global edgeNum
    global PrHdivBemToGMSH
    del edgeNum
    del PrHdivBemToGMSH


def solveIEext(g_bem,physicalSourceForIE,artificialSourceForIE,Zi,transmissionOpEval) :
    if physicalSourceForIE==True and artificialSourceForIE==True:
        rhs=np.array(np.concatenate((0.5*np.dot(Rmatrix,g_bem)-trace_Hinc.projections(),0.5*np.dot(Imatrix,g_bem)+1./Zi*trace_Einc.projections())))
    if  physicalSourceForIE==True and artificialSourceForIE==False:
        rhs =np.array(np.concatenate((-trace_Hinc.projections(),1./Zi*trace_Einc.projections())))
    if  physicalSourceForIE==False and artificialSourceForIE==True:
        rhs =np.array(np.concatenate((0.5*np.dot(Rmatrix,g_bem),0.5*np.dot(Imatrix,g_bem))))
    x=lu_solve((luExt, pivExt), rhs)
    if transmissionOpEval ==True :
        return x[0:int(len(x)/2)]
    else :
        return x[int(len(x)/2):len(x)]




def solveIEint(g_bem,transmissionOpEval) :
    rhs =0.5*np.array(np.concatenate((-np.dot(Rmatrix,g_bem),np.dot(Imatrix,g_bem))))
    x=lu_solve((luInt, pivInt), rhs)
    if transmissionOpEval == True  :
        return x[0:int(len(x)/2)]
    else :
        return x[int(len(x)/2):len(x)]


def _farField_bempp(g_bem,Zi,number_of_angles,ke,Ze): #plane y=0
    rhs=np.array(np.concatenate((0.5*np.dot(Rmatrix,g_bem)-trace_Hinc.projections(),0.5*np.dot(Imatrix,g_bem)+1./Zi*trace_Einc.projections())))
    MandJ=lu_solve((luExt, pivExt), rhs)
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
      far_field_direction=-magnetic_far * M-Ze*electric_far *M
      far_field[i][0]=np.abs(far_field_direction[0][0])*np.abs(far_field_direction[0][0])+np.abs(far_field_direction[1][0])*np.abs(far_field_direction[1][0])+np.abs(far_field_direction[2][0])*np.abs(far_field_direction[2][0])
    bistatic_SCS_computed=10 * np.log10(4 * np.pi *far_field)
    return bistatic_SCS_computed,theta_ser





def plot_farField(g_bem,Zi,number_of_angles,ke,Ze):
    plt.rcParams['figure.figsize'] = (10, 8) # Resize the figure
    bistatic_SCS_computed,theta_ser= _farField_bempp(g_bem,Zi,number_of_angles,ke,Ze)
    plt.plot(theta_ser, bistatic_SCS_computed,"+",label="bempp")
    plt.title("Bistatic SCS [dB]")
    _ = plt.xlabel('Angle (Degrees)')
    plt.legend()
    plt.show()
