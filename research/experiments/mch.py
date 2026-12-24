"""Throwaway MCH tree (arXiv 2612.25238) for measurement only. Every departure from the paper is marked DEV."""
import numpy as np
def nrm(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def protos(M,K,it=4):
    if len(M)<=K: return M.copy()
    if K==1: return nrm(M.sum(0,keepdims=True))
    I=[int(np.argmin(M@M.mean(0)))]                       # DEV: farthest-point seeding (deterministic), paper uses k-means++
    while len(I)<K: I.append(int(np.argmin((M@M[I].T).max(1))))
    P=M[I].copy()
    for _ in range(it):
        a=(M@P.T).argmax(1); S=np.zeros_like(P); np.add.at(S,a,M); ok=np.linalg.norm(S,axis=1)>1e-9; P[ok]=nrm(S[ok])
    return P
def split2(M,it=6):
    i=int(np.argmin(M@M.mean(0))); j=int(np.argmin(M@M[i])); P=M[[i,j]].copy()
    for _ in range(it):
        a=(M@P.T).argmax(1)
        if a.min()==a.max(): break
        P=nrm(np.stack([M[a==0].sum(0),M[a==1].sum(0)]))
    a=(M@P.T).argmax(1)
    if min((a==0).sum(),(a==1).sum())==0: a=np.arange(len(M))%2
    return a.astype(bool)
class Node:
    __slots__=('ids','ch','P','r','par')
    def __init__(s,ids=None,ch=None): s.ids=ids; s.ch=ch; s.P=None; s.r=0.; s.par=None
class Tree:
    def __init__(s,X,K=3,Bmax=64,Bmin=8,Cmax=16,rootmax=16,W=4,eps=.1,rho=.9,gate=True,adaptive=False,gap=.02,delta=0.,reassign=False):
        s.__dict__.update(X=X,K=K,Bmax=Bmax,Bmin=Bmin,Cmax=Cmax,rootmax=rootmax,W=W,eps=eps,rho=rho,gate=gate,adaptive=adaptive,gap=gap,delta=delta,reassign=reassign)
        s.R=[]; s.cost=0; s.moved=0; s.splits=0
    def stats(s,u):
        M=s.X[u.ids] if u.ch is None else np.concatenate([c.P for c in u.ch])
        u.P=protos(M,s.K); u.r=float(np.quantile(1-(M@u.P.T).max(1),s.rho)); s.cost+=len(M)*s.K
    def score(s,q,F):
        P=np.concatenate([u.P for u in F]); s.cost+=len(P); o=np.cumsum([0]+[len(u.P) for u in F[:-1]])
        return np.maximum.reduceat(P@q,o)
    def route(s,q,W=None):
        W=W or s.W; F=s.R
        while True:
            sc=s.score(q,F); w=W
            if s.adaptive and len(F)>W and np.sort(sc)[-1]-np.sort(sc)[-W]<s.gap: w=2*W
            k=np.argsort(-sc)[:w]
            if s.delta: k=np.union1d(k,np.where(sc>=sc.max()-s.delta)[0])
            F=[F[i] for i in k]; sc=sc[k]
            if F[0].ch is None: return F,sc                 # all leaves are at the same depth by construction
            F=[c for u in F for c in u.ch]
    def query(s,q,k=10,W=None):
        s.cost=0; F,_=s.route(q,W); ids=np.concatenate([u.ids for u in F]); s.cost+=len(ids)
        sc=s.X[ids]@q; o=np.argsort(-sc)[:k]; return ids[o],s.cost
    def up(s,u):
        while u is not None: s.stats(u); u=u.par
    def attach(s,new,par):
        new.par=par
        if par is None:
            s.R.append(new)
            if len(s.R)>s.rootmax: s.grow()
            return
        par.ch.append(new)
        if len(par.ch)>s.Cmax: s.split(par)
    def grow(s):                                            # DEV: paper never says how the root layer grows; add one parent layer
        s.R=s.group(s.R)
    def split(s,u):
        s.splits+=1
        M=s.X[u.ids] if u.ch is None else nrm(np.stack([c.P.mean(0) for c in u.ch])); a=split2(M)
        if u.ch is None: v=Node(ids=[i for i,f in zip(u.ids,a) if f]); u.ids=[i for i,f in zip(u.ids,a) if not f]
        else:
            v=Node(ch=[c for c,f in zip(u.ch,a) if f]); u.ch=[c for c,f in zip(u.ch,a) if not f]
            for c in v.ch: c.par=v
        s.stats(u); s.stats(v); s.attach(v,u.par)
        if u.ch is None and s.reassign: s.lire(u,v)
        s.up(u.par); s.up(v.par); return v
    def lire(s,u,v):                                        # EXT: SPFresh-style, after a split pull misplaced members from sibling leaves and evict from u,v
        sib=[w for w in (u.par.ch if u.par else s.R) if w.ch is None]
        for w in {id(x):x for x in sib+[u,v]}.values():
            if len(w.ids)<2: continue
            M=s.X[w.ids]; T=[u,v] if w is not u and w is not v else [x for x in sib if x is not w]
            if not T: continue
            own=(M@w.P.T).max(1); S=np.stack([(M@t.P.T).max(1) for t in T],1); s.cost+=M.shape[0]*sum(len(t.P) for t in T)
            b=S.argmax(1); mv=np.where(S.max(1)>own+1e-6)[0]
            for j in mv[::-1]:
                t=T[b[j]]
                if len(t.ids)<s.Bmax and len(w.ids)>1: t.ids.append(w.ids.pop(j)); s.moved+=1; s.stats(t)
            if len(mv): s.stats(w)
    def insert(s,i):
        x=s.X[i]
        if not s.R: n=Node(ids=[i]); s.stats(n); s.R=[n]; return
        F,sc=s.route(x); j=int(np.argmax(sc)); b=F[j]
        if not s.gate or 1-sc[j]<=(1+s.eps)*b.r or len(b.ids)<s.Bmin:
            b.ids.append(i)
            if len(b.ids)>s.Bmax: s.split(b)
            else: s.up(b)
        else: n=Node(ids=[i]); s.stats(n); s.attach(n,b.par); s.up(n.par)
    def group(s,L):                                         # DEV: spherical k-means grouping; the paper's gate does not guarantee the layer shrinks
        C=nrm(np.stack([u.P.mean(0) for u in L])); g=max(2,int(np.ceil(len(L)/(s.Cmax*.6)))); P=protos(C,g,8)
        a=(C@P.T).argmax(1); out=[]; todo=[[L[i] for i in np.where(a==k)[0]] for k in range(g)]
        while todo:
            c=todo.pop()
            if not c: continue
            if len(c)>s.Cmax:
                f=split2(nrm(np.stack([u.P.mean(0) for u in c]))); todo+= [[u for u,t in zip(c,f) if t],[u for u,t in zip(c,f) if not t]]; continue
            p=Node(ch=c); s.stats(p); out.append(p)
            for u in c: u.par=p
        return out
    def build(s,ids):                                       # paper's Algorithm 1: one flat online pass over leaves, then bottom-up layers
        rm=s.rootmax; s.rootmax=10**9
        L=[]; cap=1024; PP=np.zeros((cap,s.K,s.X.shape[1]),'f4')
        def put(j):
            nonlocal PP
            if j>=len(PP): PP=np.concatenate([PP,np.zeros_like(PP)])
            P=L[j].P; PP[j]=P[np.minimum(np.arange(s.K),len(P)-1)]
        for i in ids:
            x=s.X[i]
            if L:
                sc=(PP[:len(L)].reshape(-1,s.X.shape[1])@x).reshape(len(L),-1).max(1); s.cost+=len(L)*s.K; j=int(sc.argmax()); b=L[j]
                if not s.gate or 1-sc[j]<=(1+s.eps)*b.r or len(b.ids)<s.Bmin:
                    b.ids.append(i)
                    if len(b.ids)>s.Bmax:
                        s.splits+=1; a=split2(s.X[b.ids]); v=Node(ids=[t for t,f in zip(b.ids,a) if f]); b.ids=[t for t,f in zip(b.ids,a) if not f]; s.stats(v); L.append(v); put(len(L)-1)
                    s.stats(b); put(j); continue
            n=Node(ids=[i]); s.stats(n); L.append(n); put(len(L)-1)
        s.rootmax=rm
        while len(L)>rm: L=s.group(L)
        s.R=L; return s
    def leaves(s):
        F=s.R
        while F[0].ch is not None: F=[c for u in F for c in u.ch]
        return F
    def check(s,n):                                         # invariants
        F=s.R; d=0
        while F[0].ch is not None:
            assert all((c.par is u) for u in F for c in u.ch) and all(len(u.ch)<=s.Cmax for u in F); F=[c for u in F for c in u.ch]; d+=1
            assert len({f.ch is None for f in F})==1
        ids=sorted(i for u in F for i in u.ids); assert ids==sorted(set(ids)) and len(ids)==n,(len(ids),n); assert max(len(u.ids) for u in F)<=s.Bmax; return d+1
if __name__=='__main__':
    rng=np.random.default_rng(0); C=rng.normal(size=(30,64)); X=nrm(np.repeat(C,60,0)+.6*rng.normal(size=(1800,64))).astype('f4'); X=X[rng.permutation(1800)]
    for kw in ({},{'K':1},{'gate':False},{'reassign':True,'gate':False},{'adaptive':True,'delta':.02}):
        t=Tree(X,**kw).build(range(900)); t.check(900)
        for i in range(900,1800): t.insert(i)
        d=t.check(1800); q=X[:200]; h=c=0
        for x in q: a,n=t.query(x); h+=len(set(a)&set(np.argsort(-(X@x))[:10])); c+=n
        a,n=t.query(X[5],W=10**6); assert set(a)==set(np.argsort(-(X@X[5]))[:10])   # full beam must equal flat search
        print(kw,'depth',d,'leaves',len(t.leaves()),'recall',h/2000,'cost',c/200,'moved',t.moved)
