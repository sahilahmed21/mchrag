"""Chance-corrected comparison on ALL papers. lift = (score - chance)/(1 - chance), chance = sum p_j^2 (two random papers share a topic)."""
import sys,json; from bench import *
W,data,emb,ids=sys.argv[1:5]; labs=sys.argv[5:]; d=json.load(open(data)); d=d.get('papers',d); P=[d[i] for i in json.load(open(ids))]; X=np.load(emb).astype('f4'); nn=neigh(X); cat=[p['cat'] for p in P]; A=author_pairs(P)
def rep(n,w):
    p=np.unique(w,return_counts=True)[1]/len(w); c=(p**2).sum(); adj=lambda s:(s-c)/(1-c); print(f"  {n:34s} k={len(p):4d} max {int(p.max()*len(w)):5d} chance {c:.3f} | neighbours {adj(same(w,nn)):.3f} | category AMI {ami(cat,w):.3f}"+(f" | same-author pairs {adj(pairs(w,A)):.3f}" if A is not None else ''),flush=True)
Y=nrm(X+X[nn].mean(1)).astype('f4')                         # one step of neighbour smoothing
for f in labs:
    w=np.load(f); u=np.unique(w[w>=0]); k=len(u); C=nrm(np.stack([X[w==j].sum(0) for j in u])); full=np.where(w>=0,w,u[(X@C.T).argmax(1)]); rep(f.rsplit('lab_',1)[1][:-4],full); rep('  k-means',km(X,k)); rep('  k-means on smoothed vectors',km(Y,k))
print('pairs',None if A is None else len(A))
