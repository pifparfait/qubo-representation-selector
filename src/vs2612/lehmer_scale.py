import sys, math, itertools, numpy as np
sys.path.insert(0,'results'); sys.path.insert(0,'results/vs2612')
import qaoa_noise as N
for nc in (5,6,7,8,9):
    m=nc-1; D=np.linalg.norm(*(lambda P:(P[:,None]-P[None],))(np.random.default_rng(1).random((nc,2))),axis=2)
    P=list(itertools.permutations(range(m))); b=math.ceil(math.log2(len(P)))
    idx=[x if x<len(P) else x-len(P) for x in range(2**b)]
    L=np.array([D[0,P[i][0]]+sum(D[P[i][k],P[i][k+1]] for k in range(m-1))+D[P[i][-1],0] for i in idx]) if False else None
    # free cities 1..m
    L=np.array([D[0,P[i][0]+1]+sum(D[P[i][k]+1,P[i][k+1]+1] for k in range(m-1))+D[P[i][-1]+1,0] for i in idx])
    t=N.wht_terms(L,b); maxdeg=max(bin(S).count('1') for S in t)
    cx=sum(2*(bin(S).count('1')-1) for S in t)
    print(nc,'cities: Lehmer qubits',b,'terms',len(t),'of',2**b-1,'degree max',maxdeg,'CNOT/layer (ladder)',cx,'| one-hot qubits',m*m,'approx. quadratic terms',m*m*(m*m-1)//2)
