"""(a) growing links between topics: papers whose two best topics are (a,b), recent 4 weeks vs before, against shuffled dates. (b) areas: warm-started grouping of topic centroids; weekly stability. (c) mass deletion."""
import sys,json,datetime as dt; from bench import *; from scipy.stats import binom
D=sys.argv[1]; K=150; X=np.load(D+'/dense_potion.npy').astype('f4'); N=len(X); d=json.load(open(D+'/dense.json')); ids=json.load(open(D+'/dense_ids.json')); t0=dt.date(2026,7,29); wk=np.array([(dt.date.fromisoformat(d[i]['date'][:10])-t0).days//7 for i in ids]); T=wk.max()
n0=int((wk<4).sum()); m=Budget(X,K=K,init=np.arange(n0)); area=None; same_=[]; kept_w=[]; prev=None
for i in range(n0,N):
    m.ins(i)
    if i==N-1 or wk[i]!=wk[i+1]:
        before=dict(m.of); m.tidy(); kept_w.append(np.mean([m.of[p]==before[p] for p in before])); ks=sorted(m.T); C=m.C[ks]
        if area is None: q=faiss.Kmeans(X.shape[1],15,niter=20,spherical=True,seed=0,min_points_per_centroid=1); q.train(C); A=nrm(q.centroids)
        a=(C@A.T).argmax(1); A=np.stack([nrm(C[a==j].sum(0)) if (a==j).any() else A[j] for j in range(15)]); cur=dict(zip(ks,a)); area=cur if area is None else area
        if prev: same_.append(np.mean([cur[k]==prev[k] for k in cur if k in prev]))
        prev=cur
print('papers staying put at each weekly tidy: mean %.1f%% min %.1f%%'%(100*np.mean(kept_w),100*min(kept_w)),'| structural events',len(m.ev),'over',len(kept_w),'weeks')
print('areas: topics keeping their area week to week %.1f%%; over all %d weeks %.0f%%; sizes %s'%(100*np.mean(same_),len(same_),100*np.mean([cur[k]==area[k] for k in cur if k in area]),sorted(np.bincount(a,minlength=15).tolist())))
ks=np.array(sorted(m.T)); Z=X@m.C[ks].T; o=np.argsort(-Z,1)[:,:2]; s=np.take_along_axis(Z,o,1); sec=s[:,0]-s[:,1]<=.03; pr=np.sort(o,1)@[1000,1]
def link(wk):
    R=wk>T-4; best=[]; u,inv=np.unique(pr[sec],return_inverse=True); r=R[sec]; a=np.bincount(inv,r).astype(int); n=np.bincount(inv); p=binom.sf(a-1,n,R.mean()); oo=np.argsort(p); ok=p[oo]<=.1*np.arange(1,len(p)+1)/len(p); k=np.where(ok)[0].max()+1 if ok.any() else 0
    naive=((a/R.sum())>1.25*((n-a)/(~R).sum()))&(a>=3); return k,int(naive.sum()),[(u[j],a[j],n[j]-a[j]) for j in oo[:k]]
g=np.random.default_rng(0); k,nv,L=link(wk); nul=[link(g.permutation(wk))[:2] for _ in range(5)]
print(f'topic links: papers with a second topic {sec.mean():.0%}; growing pairs, binomial+FDR {k} (shuffled {[x[0] for x in nul]}); naive >25% growth {nv} (shuffled {[x[1] for x in nul]})'); 
from collections import Counter; import re
def lab(t): 
    idx=np.where(o[:,0]==t)[0]; j=idx[np.argsort(-Z[idx,t])[:1]]; return d[ids[j[0]]]['title'][:60]
for p,a,b in L[:5]: print('    ',a,'recent vs',b,'before:',lab(p//1000),'<->',lab(p%1000))
nn=neigh(X); w=m.lab(N); cat=np.array([d[i]['cat'] for i in ids]); q0=same(w,nn); rem=np.where(np.isin(cat,['cs.CL','cs.SE']))[0]; t1=time.time()
for p in rem: m.rem(int(p))
m.tidy(); live=np.setdiff1d(np.arange(N),rem); m.check(live); t1=time.time()-t1; Y=X[live]; w=m.lab(N)[live]; ny=neigh(Y); print(f'unfollow two categories: removed {len(rem)} of {N} in {t1:.0f}s, rules hold, topics {len(m.T)}; neighbours in same topic {same(w,ny):.3f} vs fresh k-means {same(km(Y,len(m.T)),ny):.3f}')
