from qiskit.quantum_info import SparsePauliOp, Statevector, Pauli
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt

final_time=2
num_steps=100
time_step=final_time/num_steps
num_rand=256

time=np.linspace(0,final_time,num_steps+1)

N=10
hx=0.8
hy=0.9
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

def one_step_op_evo(O,U):
    """Apply one-step operator evolution using the unitary U."""
    return U.conj().T @ O @ U

def scrambling(oper,M):
    commu=M@one_step_op_evo(oper,U0)- one_step_op_evo(oper,U0) @M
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

from qiskit.quantum_info import partial_trace
def density_matrix(state):
    return np.outer(state,state.conj())

def von_neumann_entropy(rho):
    
    eigenvalues = np.linalg.eigvalsh(rho)
    
    non_zero_eigenvalues = eigenvalues[eigenvalues > 1e-10]
    entropy = -np.sum(non_zero_eigenvalues * np.log(non_zero_eigenvalues)/np.log(2))
    return entropy

def RDM_entropy(state,k):
    entropy_list=[]
    for i in range(k):
        rho=partial_trace(Statevector(state),range(i+1,N))
        entropy_list.append(von_neumann_entropy(rho))
    return entropy_list

from scipy.linalg import eig
from qiskit.quantum_info import Statevector

def eigenvector_corresponding_to_maximal_eigenvalue(matrix):
    eigenvalues, eigenvectors = eig(matrix)
    max_eigenvalue_index = np.argmax(np.abs(eigenvalues))
    return eigenvectors[:,max_eigenvalue_index]


Op_XX = SparsePauliOp.from_sparse_list(XX_tuples, num_qubits= N).to_matrix()
Op_XX = normalize_matrix(Op_XX)
oper_test=Op_XX

# oper_test=normalize_matrix(H.to_matrix())
# import pickle

# with open('oper_test.pkl', 'rb') as f:
#     oper_test = pickle.load(f)

print('Operator norm:', np.linalg.norm(oper_test)/sqrt(d))

# initial_state=Statevector.from_label('01'*5).data
initial_state=eigenvector_corresponding_to_maximal_eigenvalue(error_operator(oper_test,U1))
initial_state = normalize_state(initial_state)  # Normalize the eigenvector

O=oper_test

state=initial_state
scrambling_value=[]
simulation_error_state1=[]
entropy1=[]
Fro_bound1=2*np.linalg.norm(M1)*np.linalg.norm(O)/d
for i in range(num_steps):
    simulation_error_state1.append(abs(state.conj().T@error_operator(O,U1)@state))
    state=U0.conj().T@state
    entropy1.append(RDM_entropy(state, 3)[2])  # Calculate entropy for the last 3 qubits

N=10
hx=0.4
hy=0.45
J=0.5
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

state=initial_state
simulation_error_state2=[]
entropy2=[]
Fro_bound2=2*np.linalg.norm(M1)*np.linalg.norm(O)/d
for i in range(num_steps):
    simulation_error_state2.append(abs(state.conj().T@error_operator(O,U1)@state))
    state=U0.conj().T@state
    entropy2.append(RDM_entropy(state, 3)[2])


N=10
b=1.4
hx=0.8*b
hy=0.9*b
J=b
d=2**N

X_tuples = [("X", [i], hx) for i in range(0, N)]
Y_tuples = [("Y", [i], hy) for i in range(0, N)]
XX_tuples = [("XX", [i, i + 1], J) for i in range(0, N - 1)]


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

state=initial_state
simulation_error_state3=[]
entropy3=[]
Fro_bound3=2*np.linalg.norm(M1)*np.linalg.norm(O)/d
for i in range(num_steps):
    simulation_error_state3.append(abs(state.conj().T@error_operator(O,U1)@state))
    state=U0.conj().T@state
    entropy3.append(RDM_entropy(state, 3)[2])

import pickle
with open('./data/HP.pkl', 'wb') as f:
    pickle.dump((simulation_error_state1, simulation_error_state2, simulation_error_state3, entropy1, entropy2, entropy3,Fro_bound1,Fro_bound2,Fro_bound3), f)


# plt.plot(time[:-1], scrambling_value,color='0.3',marker='o',markersize=5,mfc='#66C999',mec='k',linestyle='dashed',markeredgewidth=0.5)
fig, ax1 = plt.subplots()
p11=ax1.plot(time[:-1], simulation_error_state1,color='0.3',label=r'$(h_x,h_y,J)=(0.8,0.9,1)$: Trotter error',mfc='#5DBFE9',marker='o',markersize=5,mec='k',linestyle='dashed',markeredgewidth=0.5)
# p12=ax1.plot(time[:-1], simulation_error_state2,color='0.3',label=r'$(h_x,h_y,J)=(0.4,0.45,0.5)$: Trotter error',mfc='#16711F',marker='o',markersize=5,mec='k',linestyle='dashed',markeredgewidth=0.5)
p13=ax1.plot(time[:-1], simulation_error_state3,color='0.3',label=r'$(h_x,h_y,J)=(1.2,1.35,1.5)$: Trotter error',mfc="#66C999",marker='o',markersize=5,mec='k',linestyle='dashed',markeredgewidth=0.5)
p111=ax1.axhline(Fro_bound1,color='#5DBFE9',linestyle='dotted',label=r'$2\|M_1\|\|O\|/d$')
# p121=ax1.axhline(Fro_bound2,color='#16711F',linestyle='dotted',label=r'$2\|M_1\|\|O\|/d$')
p131=ax1.axhline(Fro_bound3,color="#66C999",linestyle='dotted',label=r'$2\|M_1\|\|O\|/d$')

ax2 = ax1.twinx()
p21=ax2.plot(time[:-1], entropy1,color='0.3',label=r'$(h_x,h_y,J)=(0.8,0.9,1):\ S_{123}$ ',mfc='#5DBFE9',marker='v',markersize=5,mec='k',linestyle='dashed',markeredgewidth=0.5,alpha=0.5)
# p22=ax2.plot(time[:-1], entropy2,color='0.3',label=r'$(h_x,h_y,J)=(0.4,0.45,0.5):\ S_3$ ',mfc='#66C999',marker='v',markersize=5,mec='k',linestyle='dashed',markeredgewidth=0.5,alpha=0.5)
p23=ax2.plot(time[:-1], entropy3,color='0.3',label=r'$(h_x,h_y,J)=(1.2,1.35,1.5):\ S_{123}$ ',mfc="#16711F",marker='v',markersize=5,mec='k',linestyle='dashed',markeredgewidth=0.5,alpha=0.5)

plt.xlabel('Time')
ax1.set_ylabel('one step Trotter error')
ax2.set_ylabel('Entanglement entropy')
lns=p11+p13+p21+p23
labs= [l.get_label() for l in lns]
plt.legend(lns,labs,loc=1)
plt.title('Hamiltonian with different strengths of interactions')
plt.grid()
plt.savefig('./figures/Hp.pdf',dpi=600,bbox_inches='tight')