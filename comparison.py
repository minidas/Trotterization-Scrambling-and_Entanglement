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

M1=(U1-U0)@U0.conj().T
M2=(U2-U0)@U0.conj().T

def scrambling(oper,M):
    commu=M@oper-oper@M
    return commu@commu.conj().T

from itertools import product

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


ZZ_tuples = [("ZZ", [i, i + 1], J) for i in range(0, N - 1)]
Z_tuples = [("Z", [i], 1) for i in range(0, N)]
Op_XX = SparsePauliOp.from_sparse_list(XX_tuples, num_qubits= N).to_matrix()
Op_XX = normalize_matrix(Op_XX)
oper_test=Op_XX
# XZ_tuples=[("XZ", [i, i + 1], J) for i in range(0, N - 1)]
# oper_test=normalize_matrix(SparsePauliOp.from_sparse_list(XZ_tuples, num_qubits=N).to_matrix())



Pauli_op=SparsePauliOp.from_list([('X'*N,1)],num_qubits=N).to_matrix()
Pauli_op2=SparsePauliOp.from_list([('XXIIIIIIII',1)],num_qubits=N).to_matrix()

entangled_op=oper_test
entangled_op2=normalize_matrix(SparsePauliOp.from_sparse_list(X_tuples, num_qubits=N).to_matrix())
initial_state=Statevector.from_label('+'*10).data

Pauli_error = []
Pauli_error2 = []
entangled_error2 = []
entangled_error = []
Pauli_value=[]
Pauli_value2=[]
entangled_value2=[]
entangled_value=[]
state=initial_state
# Operator after step evolutions
for step in range(num_steps):
    Pauli_error.append(abs(state.conj().T@error_operator(Pauli_op,U1)@state))
    Pauli_error2.append(abs(state.conj().T@error_operator(Pauli_op2,U1)@state))
    entangled_error2.append(abs(state.conj().T@error_operator(entangled_op2,U1)@state))
    entangled_error.append(abs(state.conj().T@error_operator(entangled_op,U1)@state))
    Pauli_value.append(abs(state.conj().T@Pauli_op@state))
    Pauli_value2.append(abs(state.conj().T@Pauli_op2@state))
    entangled_value2.append(abs(state.conj().T@entangled_op2@state))
    entangled_value.append(abs(state.conj().T@entangled_op@state))
    state=U0@state
    
plt.figure()
plt.plot(time[:-1], Pauli_error,marker='s',markersize=3,color='#BF1D2D',alpha=0.5,linestyle='dashed')
plt.plot(time[:-1], Pauli_error2,marker='s',markersize=3,color='#FF9A9B',alpha=0.5,linestyle='dashed')
plt.plot(time[:-1], entangled_error,marker='o',markersize=3,color='#1868B2',alpha=0.8)
plt.plot(time[:-1], entangled_error2,marker='o',markersize=3,color='#019092',alpha=0.8)
plt.xlabel('Time')
plt.ylabel(r'$\langle\phi(t)|U_1^\dagger OU_1-U^\dagger_0OU_0|\phi(t)\rangle$')
plt.legend([r'Pauli operator $P_1$',r'Pauli operator $P_2$',r'Entangled operator $O_1$',r'Entangled operator $O_2$'],loc='upper right')
plt.grid()
plt.savefig('./figures/comparison[+].png',dpi=600)

plt.figure()
plt.plot(time[:-1], Pauli_value,marker='o',markersize=3,color='#BF1D2D',alpha=0.5)
plt.plot(time[:-1], Pauli_value2,marker='o',markersize=3,color='#FF9A9B',alpha=0.5)
plt.plot(time[:-1], entangled_value,marker='o',markersize=3,color='#1868B2',alpha=0.8)
plt.plot(time[:-1], entangled_value2,marker='o',markersize=3,color='#019092',alpha=0.8)
plt.xlabel('Time')
plt.ylabel('Expectation value')
plt.legend([r'Pauli operator $P_1$',r'Pauli operator $P_2$',r'Entangled operator $O_1$',r'Entangled operator $O_2$'],loc='upper right')
plt.grid()
plt.savefig('./figures/comparison_expectation[+].png',dpi=600)