"""Planted emergence. 20 real concepts (tight groups of 30-80 papers) are hidden until week 10, then appear at their natural rate.
Does the MAP create a topic for each (Jaccard-like F1 >= .5)? Does a map-free BURST test on neighbours find them? Novelty: does distance rank hidden-concept papers first?
usage: emerge.py emb K seed"""
import sys,json,datetime as dt; from bench import *; from scipy.stats import binom; from sklearn.metrics import roc_auc_score as auc
e,K,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); D=e.rsplit('/',1)[0]; X=np.load(e).astype('f4'); d=json.load(open(D+'/dense.json')); ids=json.load(open(D+'/dense_ids.json')); t0=dt.date(2026,7,29); wk=np.array([(dt.date.fromisoformat(d[i]['date'][:10])-t0).days//7 for i in ids])
r=np.random.default_rng(seed); f=km(X,900,seed); sz=np.bincount(f,minlength=900); late=np.bincount(f[wk>=10],minlength=900); C=nrm(np.stack([X[f==j].sum(0) for j in range(900)])); tight=np.array([(X[f==j]@C[j]).mean() if sz[j] else 0 for j in range(900)]); cand=np.where((late>=25)&(sz<=90)&(tight>np.quantile(tight,.6)))[0]; con=r.choice(cand,20,False)
hid=np.isin(f,con); keep=~hid|(wk>=10); X=X[keep]; wk=wk[keep]; f=np.where(np.isin(f,con),f,-1)[keep]; N=len(X)
def f1(g,c): i=(f[g]==c).sum(); return 2*i/(len(g)+((f==c)&(wk<=now)).sum())
n0=int((wk<4).sum())
for kind in ('budget','budget margin=1','size64','online'):
    m=Budget(X,K=K,init=np.arange(n0),margin={'budget':1.5,'budget margin=1':1.0,'online':1e9}.get(kind,1.5)) if kind!='size64' else Map3(X,HI=64); st=n0
    if kind=='size64':
        st=0
    got={}; 
    for i in range(st,N):
        m.ins(i)
        if i==N-1 or wk[i]!=wk[i+1]:
            m.tidy(); now=wk[i]
            if now>=10:
                for c in con:
                    if c not in got:
                        t,n=np.unique([m.of[p] for p in np.where((f==c)&(wk<=now))[0]],return_counts=True)
                        if len(t) and max(f1(sorted(m.T[int(x)]),c) for x in t[np.argsort(-n)[:3]])>=.5: got[c]=now
    print(f'  map {kind:16s} topics {len(m.T)}: concepts given their own topic {len(got)}/20, median weeks {np.median([v-9 for v in got.values()]) if got else None}',flush=True)
# map-free burst: for each recent paper, how many of its 20 nearest PAST papers are from the last 4 weeks
def burst(wk,T):
    P=np.where(wk<=T)[0]; R=P[wk[P]>T-4]; I=faiss.IndexFlatIP(X.shape[1]); I.add(X[P]); nb=P[I.search(X[R],21)[1][:,1:]]; b=(wk[nb]>T-4).sum(1); return R,nb,b,binom.sf(b-1,20,len(R)/len(P))
def groups(R,nb,p,thr):
    hot=set(R[p<thr].tolist()); par={x:x for x in hot}
    def fd(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    for x,ns in zip(R,nb):
        if int(x) in hot:
            for y in ns[:10]:
                if int(y) in hot: par[fd(int(x))]=fd(int(y))
    g={}; [g.setdefault(fd(x),[]).append(x) for x in hot]; return [v for v in g.values() if len(v)>=8]
for T in (11,13):
    R,nb,b,p=burst(wk,T); s=r.permutation(wk[wk<=T]); w2=wk.copy(); w2[wk<=T]=s; R0,nb0,_,p0=burst(w2,T); thr=1e-4; G=groups(R,nb,p,thr); G0=groups(R0,nb0,p0,thr)
    hit={c for g in G for c in con if (f[g]==c).mean()>=.5}
    print(f'  burst test, {T-9} weeks after appearance: groups {len(G)}, matching planted concepts {len(hit)}/20, groups on date-shuffled data {len(G0)}; median papers per concept so far {int(np.median([((f==c)&(wk<=T)).sum() for c in con]))}',flush=True)
# novelty at the moment of appearance
past=wk<10; new=wk==10; y=f[new]>=0; I=faiss.IndexFlatIP(X.shape[1]); I.add(X[past]); c=nrm(np.stack([X[past][l==1].sum(0) if False else X[past][l].sum(0) for l in [km(X[past],K,1)==j for j in range(K)]])); Z=X[new]
print('  novelty AUC for first-week papers of unseen concepts: distance to nearest topic %.2f, to nearest paper %.2f, to 10th nearest %.2f'%(auc(y,-(Z@c.T).max(1)),auc(y,-I.search(Z,1)[0][:,0]),auc(y,-I.search(Z,10)[0][:,9])),'n',int(y.sum()))
