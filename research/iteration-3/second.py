"""Do secondary topics add real information? Coverage of a paper's 10 nearest papers by primary vs primary+secondary topics."""
import sys; from bench import *; X=np.load(sys.argv[1]).astype('f4'); K=int(sys.argv[2]); N=len(X); nn=neigh(X); m=Budget(X,K=K,init=np.arange(N//4))
for i in range(N//4,N):
    m.ins(i)
    if i%540==539: m.tidy()
ks=np.array(sorted(m.T)); C=m.C[ks]; Z=X@C.T; o=np.argsort(-Z,1)[:,:6]; s=np.take_along_axis(Z,o,1); prim=o[:,0]; P=prim[nn]; sz=np.bincount(prim,minlength=len(ks))
print('K',K,'primary only: coverage %.3f'%(P==prim[:,None]).mean(),'| margin to 2nd topic: median %.3f'%np.median(s[:,0]-s[:,1]))
for d in (.005,.01,.02,.03,.05,9):
    use=(s[:,:1]-s[:,1:4]<=d); cov=((P==prim[:,None])|((P[:,:,None]==o[:,None,1:4])&use[:,None,:]).any(2)).mean(); r=np.random.default_rng(0).integers(0,len(ks),(N,3)); rc=((P==prim[:,None])|((P[:,:,None]==r[:,None])&use[:,None,:]).any(2)).mean()
    print(f'  margin {d}: papers with a secondary {use.any(1).mean():.0%}, mean secondaries {use.sum(1).mean():.2f}, coverage {cov:.3f} (random topics {rc:.3f})')
