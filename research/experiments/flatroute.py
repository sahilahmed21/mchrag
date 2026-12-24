"""Same buckets, two routers: beam down the tree vs score every bucket centroid. usage: flatroute.py ds order(random|topic)"""
import sys; from common import *
n,order=sys.argv[1:3]; X,Q,g=load(n,''); N=len(X); rng=np.random.default_rng(0); o=rng.permutation(N)
if order=='topic':
    km=faiss.Kmeans(X.shape[1],40,niter=10,spherical=True,seed=1); km.train(X); a=(X@nrm(km.centroids).T).argmax(1); o=o[np.argsort(rng.permutation(40)[a[o]],kind='stable')]
E=topk(X,Q); t=Tree(X,gate=False,K=1).build(o[:N//2]); [t.insert(i) for i in o[N//2:]]; t.check(N)
class L(IVF):
    def __init__(s,ls): s.X=X; s.C=np.concatenate([u.P for u in ls]); s.L=[u.ids for u in ls]
v=L(t.leaves())
def need(P):
    for (a,u),(c,w) in zip(P,P[1:]):
        if u>=.95: return 100*a
        if w>=.95: return 100*float(np.exp(np.log(a)+(np.log(c)-np.log(a))*(.95-u)/(w-u)))
def cur(f): return [(c/N,score(r,g,E)[1]) for r,c in map(f,(4,8,16,32,64,128))]
A=cur(lambda w:run(t,Q,w)); B=cur(lambda w:ivfrun(v,Q,w))
print(n,order,'buckets',len(v.L),'agree95: tree',need(A),'flat-routed',need(B),'|',[(round(100*x,1),round(y,3)) for x,y in A],[(round(100*x,1),round(y,3)) for x,y in B])
