from qiskit.quantum_info import SparsePauliOp, Statevector, Pauli
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt

final_time=6
num_steps=60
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

from scipy.linalg import eig
from qiskit.quantum_info import Statevector

def eigenvector_corresponding_to_maximal_eigenvalue(matrix):
    eigenvalues, eigenvectors = eig(matrix)
    max_eigenvalue_index = np.argmax(np.abs(eigenvalues))
    return eigenvectors[:,max_eigenvalue_index]


Op_XX = SparsePauliOp.from_sparse_list(XX_tuples, num_qubits= N).to_matrix()
Op_XX = normalize_matrix(Op_XX)
oper_test=Op_XX

oper_test=normalize_matrix(H.to_matrix())
# import pickle

# with open('oper_test.pkl', 'rb') as f:
#     oper_test = pickle.load(f)

print('Operator norm:', np.linalg.norm(oper_test)/sqrt(d))

initial_state=Statevector.from_label('01'*5).data
# initial_state = rand_product_state(N)  # Generate a random product state

O=oper_test

state=initial_state
scrambling_value=[]
simulation_error_state=[]
Fro_bound=2*np.linalg.norm(M2)*np.linalg.norm(O)/d
for i in range(num_steps):
    simulation_error_state.append(abs(state.conj().T@error_operator(O,U2)@state))
    scrambling_value.append(sqrt(abs(state.conj().T@scrambling(O,M2)@state)))
    state=U0.conj().T@state

average_case_commutator=sqrt(abs(np.trace(scrambling(O,M2)))/d)
# worst_bound=np.linalg.norm(M1)/sqrt(d)
plt.plot(time[:-1], scrambling_value,color='0.3',marker='o',markersize=5,mfc='#66C999',mec='k',linestyle='dashed',markeredgewidth=0.5)
plt.plot(time[:-1], simulation_error_state,color='0.3',mfc='#5DBFE9',marker='o',markersize=5,mec='k',linestyle='dashed',markeredgewidth=0.5)
plt.plot(time[:-1], [average_case_commutator]*num_steps,color='#66C999',linestyle='dashed')
plt.plot(time[:-1], [Fro_bound]*num_steps,color='#397FC7',linestyle='dotted')
plt.xlabel('Time')
plt.ylabel('one step Trotter error')
plt.legend(['Scrambling bound','Empirical Trotter error',r'$\sqrt{Tr(|[O(\delta t),\mathcal{M}]|^2)/d}$',r'$2\|\mathcal{M}\|_F\|O\|_F$',r'$\|\mathcal{M}\|_\infty$'],loc=1)
plt.title('PF2 typical case, normalized Hamiltonian')
plt.grid()
plt.savefig('./Figures/1step_2nd-trotter[H].pdf',dpi=600,bbox_inches='tight')