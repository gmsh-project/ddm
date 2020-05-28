import bempp.api
import numpy as np
from bempp.api.linalg import gmres
from bempp.api.linalg import lu
from math import pi,cos,sin,log,exp
import scipy.special as sp
from matplotlib import pyplot as plt
import scipy.sparse
from scipy.sparse.linalg import inv
import gmsh
def __assignNumberToDof(tableConnectivity,key):
    for clee, value in tableConnectivity.items():
       if(clee[0]==key[0] and clee[1]==key[1]):
           return value
    return "BUG"

def _getBasisFunctionsVector(basisFunctions,basisFunctionsOrientation,numElements,numDofOneElemntforAllGaussPoint,numComp):
    sf=[];
    for i in range(numElements):
        sf.extend(basisFunctions[numComp*basisFunctionsOrientation[i]*numDofOneElemntforAllGaussPoint:numComp*basisFunctionsOrientation[i]*numDofOneElemntforAllGaussPoint+numComp*numDofOneElemntforAllGaussPoint])
    return sf


def _Linearmapping(jacobian,coor0,xgauss,ygauss):
    x=jacobian[0][0]*xgauss+jacobian[1][0]*ygauss+coor0[0]
    y=jacobian[0][1]*xgauss+jacobian[1][1]*ygauss+coor0[1]
    z=jacobian[0][2]*xgauss+jacobian[1][2]*ygauss+coor0[2]
    return  x,y,z
def _kintRho(kint0,rho0,x,y,z,rayon):
    return   kint0 * 2 *rho0 * exp(-(x**2+y**2+z**2)-log(2)*(x**2+y**2+z**2)/(rayon**2))

def _createMap(keysInBemDofOrder):
    allConnectivity={}
    for i in range(len(keysInBemDofOrder)):
        allConnectivity[tuple(keysInBemDofOrder[i])]=i
    return allConnectivity

def generate_rho_kint_massMatrix(kint0,rho0,keysInBemDofOrder,rayon):
    row = []
    col= []
    A = []
    vGroups = gmsh.model.getPhysicalGroups()
    allConnectivity=_createMap(keysInBemDofOrder)
    # The read-in mesh is iterated over, looping successively (nested loops) over:
    # Physical groups/Geometrical entities/Element types/Elements
    for iGroup in vGroups:
        dimGroup = iGroup[0] # 1D, 2D or 3D
        tagGroup = iGroup[1]
        vEntities = gmsh.model.getEntitiesForPhysicalGroup(dimGroup, tagGroup)
        for tagEntity in vEntities:
            dimEntity = dimGroup
            vElementTypes = gmsh.model.mesh.getElementTypes(dimEntity,tagEntity)
            for elementType in vElementTypes:
                vTags, vNodes = gmsh.model.mesh.getElementsByType(elementType, tagEntity)
                numElements = len(vTags)
                if dimEntity==2:
                    key,_=gmsh.model.mesh.getKeysForElements(elementType,'H1Legendre1',tagEntity,False)
                    Ndof=gmsh.model.mesh.getNumberOfKeysForElements(elementType, 'H1Legendre1')
                    intPoin,weigh=gmsh.model.mesh.getIntegrationPoints(elementType, 'Gauss10')
                    numComp,basisFunctions,numOrientations=gmsh.model.mesh.getBasisFunctions(elementType, intPoin,'H1Legendre1')
                    numDofOneElemntforAllGaussPoint=int(len(basisFunctions)/numOrientations)
                    basisFunctionsOrientation=gmsh.model.mesh.getBasisFunctionsOrientationForElements(elementType, 'H1Legendre1',tagEntity);
                    sf= _getBasisFunctionsVector(basisFunctions,basisFunctionsOrientation,numElements,numDofOneElemntforAllGaussPoint,numComp)
                    weights = np.array(weigh)
                    numGaussPoints = len(weights)
                    sf = np.array(sf).reshape((numElements,numGaussPoints,-1))
                    qjac, qdet, qpoint = gmsh.model.mesh.getJacobians(elementType,intPoin, tagEntity)
                    qdet = np.array(qdet).reshape((numElements, numGaussPoints))
                    jacob = np.array(qjac).reshape((numElements, numGaussPoints, 3, 3))
                    func=[]
                    _,elementTa,nodeElem=gmsh.model.mesh.getElements(2,tagEntity)
                    nodeEle=nodeElem[0]
                    for k1 in range(  numElements):
                        funcEle=[]
                        coor0,_=gmsh.model.mesh.getNode(nodeEle[3*k1])
                        for k2 in range(  numGaussPoints):
                             funcElGaus=[]
                             k3=0
                             x,y,z=_Linearmapping(jacob[k1][k2],coor0,intPoin[3*k2],intPoin[3*k2+1])
                             f=_kintRho(kint0,rho0,x,y,z,rayon)
                             while (k3< Ndof):
                                 funcElGaus.append(f*sf[k1][k2][k3])
                                 k3=k3+1
                             funcEle.append(funcElGaus)
                        func.append(funcEle)
                    func=np.array(func)
                    # Gauss integration
                    localMatMass = np.einsum("egi,egj,eg,g->eij",  func, sf, qdet, weights)
                    #connectivity information
                    connectivityinEntity=[]
                    for i in range(numElements):
                        Elementconnectivity=[]
                        for k in range(Ndof):
                             num=__assignNumberToDof(allConnectivity, key[k+i*Ndof])
                             Elementconnectivity.append(num)
                        connectivityinEntity.append(Elementconnectivity)
                    #assembly
                    for e in range (numElements):
                        for iloc in range(Ndof):
                            igl=connectivityinEntity[e][iloc]
                            for jloc in range(Ndof):
                                jgl=connectivityinEntity[e][jloc]
                                row.append(igl)
                                col.append(jgl)
                                A.append(localMatMass[e][iloc][jloc])

    A=np.array(A)
    row=np.array(row)
    col=np.array(col)
    A = scipy.sparse.coo_matrix((A,(row,col) ),  shape=(len(allConnectivity), len(allConnectivity))).tocsr()
    return A.toarray()

def pre(kout, elementsNode0, elementsNode1, elementsNode2, nodesCoordX, nodesCoordY, nodesCoordZ, kint0,rho0,keysInBemDofOrder,rayon) :
    global Matrixlhs
    global dirichlet_inc
    global neumann_inc
    global p1_space
    global Tp
    global J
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
    adjlp= bempp.api.operators.boundary.helmholtz.adjoint_double_layer(p1_space, p1_space, p1_space, kout)
    hlp=-bempp.api.operators.boundary.helmholtz.hypersingular(p1_space, p1_space, p1_space, kout)
    Jrhokint=generate_rho_kint_massMatrix(kint0,rho0,keysInBemDofOrder,rayon)
    J=Id.weak_form().A.toarray()
    Tp=1j*np.linalg.inv(J)*Jrhokint
    k_vec = kout*np.array([0,0,1])
    @bempp.api.complex_callable
    def u_i(x, n, domain_index, result) : result[0] = np.exp(1j *np.dot(x,k_vec))
    @bempp.api.complex_callable
    def Dnu_i(x, n, domain_index, result) : result[0] = 1j*np.exp(1j *np.dot(x,k_vec))*np.dot(n,k_vec)
    dirichlet_inc= bempp.api.GridFunction(p1_space, fun = u_i)
    neumann_inc= bempp.api.GridFunction(p1_space, fun = Dnu_i)
    Matrixlhs = np.block([[0.5*1j*Jrhokint+hlp.weak_form().A,-adjlp.weak_form().A],[dlp.weak_form().A,-slp.weak_form().A+0.5*np.dot(J,np.linalg.inv(Tp))]])

def solveIE(g_bem,physicalSourceForIE,artificialSourceForIE) :
    if physicalSourceForIE==True and artificialSourceForIE==True:
        rhs =np.block([ -neumann_inc.projections()+ 0.5* np.dot(J,g_bem),- dirichlet_inc.projections()+0.5*np.dot(J,np.linalg.solve(Tp,g_bem))])
    if  physicalSourceForIE==True and artificialSourceForIE==False:
        rhs =np.block([-neumann_inc.projections(),- dirichlet_inc.projections()])
    if  physicalSourceForIE==False and artificialSourceForIE==True:
        rhs =np.block([ 0.5* np.dot(J,g_bem),0.5*np.dot(J,np.linalg.solve(Tp,g_bem))])
    x=np.linalg.solve(Matrixlhs,rhs)
    return x[0:int(len(x)/2)]

def _farField_bempp(u_bem,g_bem,number_of_angles,kout): #plane y=0
    grid_dirichlet_ext = bempp.api.GridFunction(p1_space, coefficients=u_bem)
    neumann_ext=np.array(g_bem)-np.dot(Tp,np.array(u_bem))
    grid_neumann_ext = bempp.api.GridFunction(p1_space, coefficients=neumann_ext)
    h_theta_ser = (360.)/number_of_angles
    direction = np.zeros((3,1))
    theta_ser = np.zeros((number_of_angles+1,1),dtype=np.complex)
    champ_lointain = np.zeros((number_of_angles+1,1),dtype=np.complex)
    for i in range(0,int(number_of_angles+1)) :
      theta_ser[i,0] = h_theta_ser*i
      direction[0,0] = sin(((2.*pi)/360.)*h_theta_ser*i)
      direction[2,0] = cos(((2.*pi)/360.)*h_theta_ser*i)
      slp_far_field = bempp.api.operators.far_field.helmholtz.single_layer(p1_space,direction,kout)
      slp_far_field = slp_far_field * grid_neumann_ext
      dlp_far_field = bempp.api.operators.far_field.helmholtz.double_layer(p1_space,direction,kout)
      dlp_far_field = dlp_far_field * grid_dirichlet_ext
      champ_lointain[i,0] = -slp_far_field[0,0] + dlp_far_field[0,0]
    return 10*np.log10(4*pi*np.abs(champ_lointain)**2),theta_ser

def plot_farField(nbrOfterm,number_of_angles,u_bem,g_bem,kout):
    plt.rcParams['figure.figsize'] = (10, 8) # Resize the figure
    bistatic_SCS_computed,theta_ser= _farField_bempp(u_bem,g_bem,number_of_angles,kout)
    plt.plot(theta_ser, bistatic_SCS_computed,"+",label="bempp")
    plt.title("Bistatic SCS [dB]")
    _ = plt.xlabel('Angle (Degrees)')
    plt.legend()
    plt.show()
