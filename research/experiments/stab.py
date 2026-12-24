"""Topic stability: add x% docs to an index; how many buckets need a new summary, incremental vs rebuild. usage: stab.py ds order"""
import sys; from common import *
n,order=sys.argv[1:3]; X,Q,g=load(n,''); N=len(X); rng=np.random.default_rng(0); o=rng.permutation(N); h=int(N*.9)
if order=='topic':
    km=faiss.Kmeans(X.shape[1],40,niter=10,spherical=True,seed=1); km.train(X); a=(X@nrm(km.centroids).T).argmax(1); o=o[np.argsort(rng.permutation(40)[a[o]],kind='stable')]
def cov(old,new):                    # share of old buckets that still exist: best Jaccard >= .8, old docs only
    w={i:j for j,b in enumerate(new) for i in b}; k=0
    for b in old:
        c=np.bincount([w[i] for i in b]); j=c.argmax(); u=len(b)+sum(i in O for i in new[j])-c[j]; k+=c[j]/u>=.8
    return k/len(old)
t=Tree(X,gate=False,K=1).build(o[:h]); old=[list(u.ids) for u in t.leaves()]; O=set(map(int,o[:h])); M=len(old)
for pct in (.01,.05,.1):
    m=h+int(round(h*pct)) if pct<.1 else N
    for i in o[sum(len(u.ids) for u in t.leaves()):m]: t.insert(i)
    L=t.leaves(); S0=[set(b) for b in old]; ow={i:j for j,b in enumerate(old) for i in b}; touched=mat=0
    for u in L:
        c=[ow[i] for i in u.ids if i in ow]; s=S0[max(set(c),key=c.count)] if c else set(); U=set(u.ids)
        touched+= U!=s; mat+= len(U&s)/len(U|s)<.8
    r=[list(u.ids) for u in Tree(X,gate=False,K=1).build(o[:m]).leaves()] if n!='fiqa' else None
    print(n,order,f'+{100*(m-h)/h:.0f}% docs ({m-h}): buckets {M}->{len(L)}, touched {100*touched/len(L):.0f}%, changed >20% {100*mat/len(L):.0f}% | old buckets preserved: incremental {100*cov(old,[u.ids for u in L]):.0f}%',f'rebuild(same order) {100*cov(old,r):.0f}%' if r else '',flush=True)
if n!='fiqa':
    r=[list(u.ids) for u in Tree(X,gate=False,K=1).build(rng.permutation(N)).leaves()]; v=IVF(X,o,len(r)); print(n,order,f'rebuild(shuffled) preserves {100*cov(old,r):.0f}%, rebuild with k-means {100*cov(old,[b for b in v.L if b]):.0f}%')
