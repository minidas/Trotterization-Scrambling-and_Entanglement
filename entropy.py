from qiskit.quantum_info import SparsePauliOp, Statevector, Pauli
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt

final_time=10
num_steps=100
time_step=final_time/num_steps
num_rand=256

time=np.linspace(0,final_time,num_steps+1)

N=10
hx=0.809
hy=0.9045
J=1
d=2**N

X_tuples = [("X", [i], hx) for i in range(0, N)]
Y_tuples = [("Y", [i], hy) for i in range(0, N)]
XX_tuples = [("XX", [i, i + 1], J) for i in range(0, N - 1)]

    # We create the Hamiltonian as a SparsePauliOp, via the method
    # `from_sparse_list`, and multiply by the interaction term.
H = SparsePauliOp.from_sparse_list([*X_tuples, *Y_tuples, *XX_tuples], num_qubits= N)


from scipy.linalg import expm

# We decompose the Hamiltonian into the sum of the terms A and B
A = SparsePauliOp.from_sparse_list([*X_tuples, *XX_tuples], num_qubits= N)
B = SparsePauliOp.from_sparse_list([*Y_tuples], num_qubits= N)
UA = expm(-1j * 0.5 * time_step * A.to_matrix())
UB = expm(-1j * time_step * B.to_matrix())
# First-order Trotter-Suzuki decomposition
U1 = UA @ UA @ UB
U2 = UA @ UB @ UA
# Exact evolution
U0 = expm(-1j * time_step * H.to_matrix())

M1=U0.conj().T@(U1-U0)
M2=U0.conj().T@(U2-U0)

def scrambling(oper,M):
    commu=M@oper-oper@M
    return commu@commu.conj().T

import random as rand
from itertools import product

def rand_PS(N):
    # Generate a random Pauli string
    temp_tuple=''
    for i in range(N):
        temp_tuple+=rand.choice('IXYZ')

    Entangled_Op=SparsePauliOp.from_list([(temp_tuple,1)])
    O=Entangled_Op.to_matrix()
    return O

def rand_local_PS(N,k):
    characters = [''] * N
    selected_positions = rand.sample(range(N), N-k)

    for pos in selected_positions:
        characters[pos] = 'I'

# Fill the remaining positions with random choices from ['I', 'X', 'Y', 'Z']
    for i in range(N):
        if i not in selected_positions:
            characters[i] = rand.choice(['I', 'X', 'Y', 'Z'])

# Join the list into a string and print
    result = ''.join(characters)
    return SparsePauliOp.from_list([(result, 1)]).to_matrix()

def rand_state(N):
    # Generate a random state
    state=np.zeros(2**N,dtype='complex128')
    for i in range(2**N):
        state[i]=rand.uniform(-1,1)+rand.uniform(-1,1)*1j
    state=state/np.linalg.norm(state)
    return state

def rand_product_state(N):
    temp_state=''
    for i in range(N):
        temp_state+=rand.choice('01+-rl')
    product_state = Statevector.from_label(temp_state)
    return product_state.data

def normalize_matrix(O):
    # Normalize a matrix
    return O/np.linalg.norm(O,2)

def normalize_state(state):
    # Normalize a state vector
    return state/np.linalg.norm(state)

def local_PS_list(N,k):
    PS_list=[]
    for x in product('IXYZ',repeat=k):
        PS_list.append(SparsePauliOp.from_list([(''.join(x)+'I'*(N-k),1)]))
    return PS_list

def Z_op_list(N):
    Z_list=[]
    for x in product('IZ',repeat=N):
        Z_list.append(SparsePauliOp.from_list([(''.join(x),1)]))
    return Z_list

def error_operator(operater,U):
    return U0.conj().T @ operater @ U0 - U.conj().T @ operater @ U

def rand_local_PSCombin(N,num_PS,support_width):
    # Generate a list of random Pauli strings
    obs=np.zeros((2**N,2**N),dtype='complex128')
    for i in range(num_PS):
        obs+=rand_local_PS(N,support_width)
    return obs

def rand_PSCombin(N,num_PS):
    obs=np.zeros((2**N,2**N),dtype='complex128')
    for i in range(num_PS):
        obs+=rand_PS(N)
    obs=obs/num_PS
    return obs
num_rand_PS=2**(N-2)#number of random Pauli strings


# A highly entangled operator
ZZ_tuples=[("ZZ", [i, i + 1], J) for i in range(0, N - 1)]
XZ_tuples=[("XZ", [i, i + 1], J) for i in range(0, N - 1)]
oper_test=normalize_matrix(SparsePauliOp.from_sparse_list(ZZ_tuples, num_qubits=N).to_matrix())
print(np.linalg.norm(oper_test)/sqrt(d))
O=U0.conj().T@oper_test@U0

from qiskit.quantum_info import partial_trace
def density_matrix(state):
    return np.outer(state,state.conj())

def von_neumann_entropy(rho):
    # 计算密度矩阵的特征值
    eigenvalues = np.linalg.eigvalsh(rho)
    # 过滤掉接近零的特征值以避免数值问题
    non_zero_eigenvalues = eigenvalues[eigenvalues > 1e-10]
    entropy = -np.sum(non_zero_eigenvalues * np.log(non_zero_eigenvalues)/np.log(2))
    return entropy

def RDM_entropy(state,k):
    entropy_list=[]
    for i in range(k):
        rho=partial_trace(Statevector(state),range(i+1,N))
        entropy_list.append(von_neumann_entropy(rho))
    return entropy_list

# import pickle
# with open('./initial_state.pkl', 'rb') as f:
#     initial_state = pickle.load(f)
initial_state=Statevector.from_label('+'*N).data

support_width=4
state=[]
evo_entropy_list=[]
Oinduced_entropy_list=[]
M1induced_entropy_list=[]

state_temp=initial_state
for i in range(num_steps):
    state_temp=U0@state_temp
    state.append(state_temp)
    evo_entropy_list.append(RDM_entropy(state_temp,support_width))
    Oinduced_entropy_list.append(RDM_entropy(normalize_state(O@state_temp),support_width))
    M1induced_entropy_list.append(RDM_entropy(normalize_state(M1@state_temp),support_width))

# plt.plot(time[:-1],np.array(evo_entropy_list)[:,0],label=r'$S_1$',color='0.3',mfc='#FF7071',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.2,marker='o',markersize=5)
plt.plot(time[:-1],np.array(evo_entropy_list)[:,1],label=r'$S_{12}$',color='0.3',mfc='#FF7071',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.4,marker='o',markersize=5)
plt.plot(time[:-1],np.array(evo_entropy_list)[:,2],label=r'$S_{123}$',color='0.3',mfc='#FF7071',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.6,marker='o',markersize=5)
plt.plot(time[:-1],np.array(evo_entropy_list)[:,3],label=r'$S_{1234}$',color='0.3',mfc='#FF7071',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.8,marker='o',markersize=5)
# plt.plot(time[:-1],np.array(Oinduced_entropy_list)[:,0],label=r'$O(\delta t)$-induced $S_1$',color='0.3',mfc='#F98F34',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.2,marker='o',markersize=5)
plt.plot(time[:-1],np.array(Oinduced_entropy_list)[:,1],label=r'$O(\delta t)$-induced $S_{12}$',color='0.3',mfc='#F98F34',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.4,marker='o',markersize=5)
plt.plot(time[:-1],np.array(Oinduced_entropy_list)[:,2],label=r'$O(\delta t)$-induced $S_{123}$',color='0.3',mfc='#F98F34',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.6,marker='o',markersize=5)
plt.plot(time[:-1],np.array(Oinduced_entropy_list)[:,3],label=r'$O(\delta t)$-induced $S_{1234}$',color='0.3',mfc='#F98F34',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.8,marker='o',markersize=5)
# plt.plot(time[:-1],np.array(M1induced_entropy_list)[:,0],label=r'$\mathcal{M}$-induced $S_1$',color='0.3',mfc='#6FDCB5',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.2,marker='o',markersize=5)
plt.plot(time[:-1],np.array(M1induced_entropy_list)[:,1],label=r'$\mathcal{M}$-induced $S_{12}$',color='0.3',mfc='#6FDCB5',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.4,marker='o',markersize=5)
plt.plot(time[:-1],np.array(M1induced_entropy_list)[:,2],label=r'$\mathcal{M}$-induced $S_{123}$',color='0.3',mfc='#6FDCB5',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.6,marker='o',markersize=5)
plt.plot(time[:-1],np.array(M1induced_entropy_list)[:,3],label=r'$\mathcal{M}$-induced $S_{1234}$',color='0.3',mfc='#6FDCB5',mec='k',markeredgewidth=0.5,linestyle='dashed',alpha=0.8,marker='o',markersize=5)
plt.legend(loc='upper right')
plt.xlabel('Time')
plt.ylabel('Entropy')
plt.grid()
plt.savefig('./Figures/induced_entropy.pdf',dpi=600)