"""How arbitrary is the map? Agreement (AMI) between maps built from different arrival orders, against the agreement between k-means seeds."""
import sys; from bench import *; X=np.load(sys.argv[1]).astype('f4'); K=int(sys.argv[2]); N=len(X); nn=neigh(X)
def go(kind,s):
    if kind=='kmeans': return km(X,K,s)
    o=np.arange(N) if s==0 else np.arange(N)[::-1] if s==1 else np.random.default_rng(s).permutation(N); Y=X[o]
    if kind=='budget':
        m=Budget(Y,K=K,init=np.arange(N//4)); r=range(N//4,N)
    else: m=Map3(Y,HI=64); r=range(N)
    for i in r:
        m.ins(i)
        if i%540==539: m.tidy()
    w=np.empty(N,int); w[o]=m.lab(N); return w
for k in ('kmeans','budget','size64'):
    L=[go(k,s) for s in range(4)]; print(k,'AMI between runs %.3f (min %.3f)'%(np.mean([ami(L[i],L[j]) for i in range(4) for j in range(i)]),min(ami(L[i],L[j]) for i in range(4) for j in range(i))),'nn',[round(same(w,nn),3) for w in L],'topics',[len(set(w)) for w in L],flush=True)
