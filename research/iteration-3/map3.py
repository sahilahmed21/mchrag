"""Experiment-only topic map (flat topics). Pluggable split rule. Records lineage events."""
import numpy as np
from scipy.stats import anderson
def nrm(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def two(M,mf=.25,it=8):
    i=int(np.argmin(M@M.mean(0))); j=int(np.argmin(M@M[i])); P=M[[i,j]].copy(); lo=max(1,int(np.ceil(len(M)*mf)))
    for _ in range(it):
        d=M@(P[0]-P[1]); o=np.argsort(-d); k=int(np.clip((d>0).sum(),lo,len(M)-lo)); a=np.zeros(len(M),bool); a[o[k:]]=True; P=nrm(np.stack([M[~a].sum(0),M[a].sum(0)]))
    return a,P
def bimodal(M,P):
    """G-means test: is the projection on the split axis non-Gaussian? returns Anderson-Darling statistic."""
    x=M@(P[0]-P[1]); return anderson(x,'norm',method='interpolate').statistic if x.std()>1e-9 else 0.
class Map3:
    """rule 'size': split over HI. rule 'coh': test at each 25% growth from SOFT, split if AD>crit; CAP is a hard limit (None = none)."""
    def __init__(s,X,HI=64,LO=8,rule='size',soft=32,crit=1.8,cap=None,mf=.25):
        s.__dict__.update(X=X,HI=HI,LO=LO,rule=rule,soft=soft,crit=crit,cap=cap,mf=mf); d=X.shape[1]; s.C=np.zeros((64,d),'f4'); s.S=np.zeros((64,d)); s.T={}; s.of={}; s.nx=0; s.ev=[]; s.now=0; s.tested={}
    def _new(s,ids):
        t=s.nx; s.nx+=1
        if t>=len(s.S): s.S=np.concatenate([s.S,np.zeros_like(s.S)]); s.C=np.concatenate([s.C,np.zeros_like(s.C)])
        s.T[t]=set(ids); s._re(t)
        for p in ids: s.of[p]=t
        return t
    def _re(s,t): s.S[t]=s.X[list(s.T[t])].sum(0) if s.T[t] else 0; s.C[t]=nrm(s.S[t])
    def near(s,x): return int(np.argmax(s.C[:s.nx]@x))         # dead topics have zero centroid; real cosines here are > 0
    def ins(s,p):
        if not s.T: s._new([p]); return
        t=s.near(s.X[p]); s.T[t].add(p); s.of[p]=t; s.S[t]+=s.X[p]; s.C[t]=nrm(s.S[t]); s.maybe(t)
    def maybe(s,t):
        n=len(s.T[t])
        if s.rule=='size': go=n>s.HI
        else:
            if n<s.soft: return
            go=s.cap is not None and n>s.cap
            if not go:
                if n<1.25*s.tested.get(t,0): return
                s.tested[t]=n; m=sorted(s.T[t]); a,P=two(s.X[m],s.mf); go=bimodal(s.X[m],P)>s.crit and min(a.sum(),(~a).sum())>=s.LO
        if go: s.split(t)
    def split(s,t):
        m=sorted(s.T[t]); a,_=two(s.X[m],s.mf); L=[p for p,f in zip(m,a) if not f]; R=[p for p,f in zip(m,a) if f]
        if len(L)<len(R): L,R=R,L
        s.T[t]=set(L); s._re(t); u=s._new(R); s.tested[t]=len(L); s.tested[u]=len(R); s.ev.append((s.now,'split',t,u,len(R)))
        for k in (t,u):
            if s.rule=='size' and len(s.T[k])>s.HI: s.split(k)
    def kill(s,t):
        ps=sorted(s.T.pop(t)); s.S[t]=0; s.C[t]=0; dst=[]
        for q in ps: s.of.pop(q); s.ins(q); dst.append(s.of[q])
        s.ev.append((s.now,'dissolve',t,max(set(dst),key=dst.count) if dst else -1,len(ps)))
    def rem(s,p):
        t=s.of.pop(p); s.T[t].discard(p); s.S[t]-=s.X[p]; s.C[t]=nrm(s.S[t])
        if len(s.T[t])<s.LO and len(s.T)>1: s.kill(t)
    def tidy(s,maxmove=None):
        ps=np.array(sorted(s.of)); ks=np.array(sorted(s.T)); own=np.array([s.of[p] for p in ps]); b=np.empty(len(ps),int); sim=np.empty(len(ps)); 
        for a in range(0,len(ps),4096): z=s.X[ps[a:a+4096]]@s.C[ks].T; j=z.argmax(1); b[a:a+4096]=ks[j]; sim[a:a+4096]=z[np.arange(len(j)),j]
        ch=np.where((b!=own)&(sim>(s.X[ps]*s.C[own]).sum(1)+1e-7))[0]
        for i in ch: p=int(ps[i]); s.T[own[i]].discard(p); s.T[int(b[i])].add(p); s.of[p]=int(b[i])
        for t in ks: s._re(int(t))
        for t in map(int,ks):
            if t in s.T: s.maybe(t)
        for t in map(int,ks):
            if t in s.T and len(s.T[t])<s.LO and len(s.T)>1: s.kill(t)
        return len(ch)
    def groups(s): return [sorted(v) for v in s.T.values()]
    def lab(s,N):
        w=-np.ones(N,int)
        for t,v in s.T.items(): w[list(v)]=t
        return w
    def check(s,live):
        assert set(s.of)==set(live) and sum(map(len,s.T.values()))==len(s.of) and all(p in s.T[t] for p,t in s.of.items())
        if s.rule=='size': assert max(map(len,s.T.values()))<=s.HI

class Budget(Map3):
    """Online spherical k-means with a topic budget K. Weekly: one Lloyd pass, then split the topic with the largest objective gain
    and merge the closest pair, only while gain > margin * cost. Objective = sum of cosine to own centroid = sum over topics |S_t|."""
    def __init__(s,X,K=250,LO=8,margin=1.5,maxev=1000,mf=.0,init=None):
        super().__init__(X,LO=LO,rule='none',mf=mf); s.K,s.margin,s.maxev=K,margin,maxev
        if init is not None:
            import faiss; q=faiss.Kmeans(X.shape[1],K,niter=20,spherical=True,seed=0,min_points_per_centroid=1); q.train(X[init]); a=(X[init]@nrm(q.centroids).T).argmax(1)
            for j in range(K):
                g=[int(init[i]) for i in np.where(a==j)[0]]
                if g: s._new(g)
    def maybe(s,t): pass
    def gain(s,t):
        m=sorted(s.T[t])
        if len(m)<2*s.LO: return 0.,None
        a,_=two(s.X[m],max(s.mf,s.LO/len(m)))
        g=np.linalg.norm(s.X[m][a].sum(0))+np.linalg.norm(s.X[m][~a].sum(0))-np.linalg.norm(s.S[t]); return float(g),[p for p,f in zip(m,a) if f]
    def tidy(s,maxmove=None):
        mv=super().tidy(); G={t:s.gain(t) for t in s.T}; n=0
        while n<s.maxev:
            t=max(G,key=lambda k:G[k][0]); g,R=G[t]
            if not R: break
            ks=np.array(sorted(s.T)); V=s.S[ks]; L=np.linalg.norm(V,axis=1); D=V@V.T; U=np.sqrt(np.maximum(L[:,None]**2+L[None]**2+2*D,0)); cost=L[:,None]+L[None]-U; cost[np.diag_indices(len(ks))]=np.inf
            if t in s.T: i=int(np.where(ks==t)[0][0]); cost[i]=np.inf; cost[:,i]=np.inf
            i,j=np.unravel_index(cost.argmin(),cost.shape); over=len(s.T)>=s.K
            if over and g<=s.margin*cost[i,j]: break
            if over:
                a,b=int(ks[i]),int(ks[j]); a,b=(a,b) if len(s.T[a])>=len(s.T[b]) else (b,a); mvd=s.T.pop(b); s.S[b]=0; s.C[b]=0; s.T[a]|=mvd; s._re(a); s.ev.append((s.now,'merge',b,a,len(mvd)))
                for p in mvd: s.of[p]=a
                G.pop(b,None); G[a]=s.gain(a)
            R=[p for p in R if s.of[p]==t]; Lf=s.T[t]-set(R)
            if len(R)>len(Lf): R=list(Lf)
            s.T[t]-=set(R); s._re(t); u=s._new(R); s.ev.append((s.now,'split',t,u,len(R))); G[t]=s.gain(t); G[u]=s.gain(u); n+=1
        return mv
