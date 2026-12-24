"""Ceiling check, no tree involved: share of flat top-10 / gold that lives in the query's own LSH bucket."""
import sys; from common import *
for n in sys.argv[2:]:
    X,Q,g=load(n,sys.argv[1]); E=topk(X,Q); fg,_=score(E,g,E)
    for m in (1,2,3,4,6):
        A=[];G=[]
        for seed in range(10):
            H=np.random.default_rng(seed).normal(size=(m,X.shape[1])); w=1<<np.arange(m); kx=(X@H.T>=0)@w; kq=(Q@H.T>=0)@w
            A.append(np.mean(kx[E]==kq[:,None])); G.append(np.mean([np.mean([kx[t]==k for t in s]) for s,k in zip(g,kq)]))
        print(f'{n[:8]:8s} m={m}: flat top-10 reachable {100*np.mean(A):.0f}% (min {100*min(A):.0f} max {100*max(A):.0f}), gold reachable {100*np.mean(G):.0f}%')
