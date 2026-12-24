"""Throwaway: fixed two-level map. paper -> nearest topic (exact, no beam) -> area. Split over HI, dissolve under LO."""
import numpy as np
def nrm(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def two(M,minfrac=.25,it=8):
    i=int(np.argmin(M@M.mean(0))); j=int(np.argmin(M@M[i])); P=M[[i,j]].copy(); lo=max(1,int(np.ceil(len(M)*minfrac)))
    for _ in range(it):
        d=M@(P[0]-P[1]); o=np.argsort(-d); k=int(np.clip((d>0).sum(),lo,len(M)-lo)); a=np.zeros(len(M),bool); a[o[k:]]=True   # balanced 2-means: each side keeps >= minfrac
        P=nrm(np.stack([M[~a].sum(0),M[a].sum(0)]))
    return a
class Map:
    def __init__(s,X,HI=64,LO=8,AH=16,AL=3,minfrac=.25):
        s.X=X;s.HI,s.LO,s.AH,s.AL,s.mf=HI,LO,AH,AL,minfrac; s.T={};s.A={};s.of={};s.ar={};s.S={};s.n=0;s.ev=[]
    def new(s): s.n+=1; return s.n
    def cen(s,ids): return nrm(np.stack([s.S[i] for i in ids]))
    def ins(s,p,avoid=None):
        x=s.X[p]
        if not s.T: a=s.new();t=s.new();s.A[a]={t};s.ar[t]=a;s.T[t]={p};s.of[p]=t;s.S[t]=x.astype('f8').copy();return t
        ks=list(s.T); t=ks[int(np.argmax(s.cen(ks)@x))]; s.T[t].add(p);s.of[p]=t;s.S[t]+=x
        if len(s.T[t])>s.HI: s.split(t)
        return s.of[p]
    def split(s,t):
        m=sorted(s.T[t]); a=two(s.X[m],s.mf); L=[p for p,f in zip(m,a) if not f]; R=[p for p,f in zip(m,a) if f]
        if len(L)<len(R): L,R=R,L                                   # larger half keeps the id, so labels and links survive
        u=s.new(); s.T[t]=set(L);s.T[u]=set(R)
        for p in R:s.of[p]=u
        for k in (t,u): s.S[k]=s.X[list(s.T[k])].sum(0).astype('f8')
        g=s.ar[t]; s.A[g].add(u); s.ar[u]=g; s.ev.append(('split',t,u))
        if len(s.A[g])>s.AH:
            k=sorted(s.A[g]); f=two(s.cen(k),s.mf); h=s.new(); s.A[h]={x for x,y in zip(k,f) if y}; s.A[g]-=s.A[h]
            for x in s.A[h]: s.ar[x]=h
            s.ev.append(('area',g,h))
    def rem(s,p):
        t=s.of.pop(p); s.T[t].discard(p); s.S[t]-=s.X[p]
        if len(s.T[t])<s.LO and len(s.T)>1:
            ps=sorted(s.T.pop(t)); del s.S[t]; g=s.ar.pop(t); s.A[g].discard(t); s.ev.append(('dissolve',t))
            if len(s.A[g])<s.AL and len(s.A)>1:
                r=sorted(s.A.pop(g)); 
                for k in r:
                    gs=sorted(s.A); c=nrm(np.stack([s.cen(sorted(s.A[a])).mean(0) for a in gs])); h=gs[int(np.argmax(c@nrm(s.S[k])))]; s.A[h].add(k); s.ar[k]=h
            for q in ps: del s.of[q]; s.ins(q)
    def check(s,live):
        assert set(s.of)==set(live) and sum(map(len,s.T.values()))==len(live); assert all(p in s.T[t] for p,t in s.of.items()); assert max(map(len,s.T.values()))<=s.HI
        assert sorted(x for a in s.A.values() for x in a)==sorted(s.T) and all(k in s.A[s.ar[k]] for k in s.T) and all(s.A.values())
        for t in s.T: assert np.allclose(s.S[t],s.X[list(s.T[t])].sum(0),atol=1e-3)
    def tidy(s,passes=1,margin=0.):
        """Move each paper to its nearest topic centroid (warm-started Lloyd step). Topic ids persist. Returns papers moved."""
        mv=0
        for _ in range(passes):
            ks=sorted(s.T); C=s.cen(ks); ps=np.array(sorted(s.of)); sc=s.X[ps]@C.T; b=sc.argmax(1); ix={k:i for i,k in enumerate(ks)}; own=np.array([ix[s.of[p]] for p in ps]); r=np.arange(len(ps)); ch=np.where(sc[r,b]>sc[r,own]+margin)[0]; mv+=len(ch)
            for i in ch: p=int(ps[i]); s.T[s.of[p]].discard(p); s.T[ks[b[i]]].add(p); s.of[p]=ks[b[i]]
            for k in ks: s.S[k]=s.X[list(s.T[k])].sum(0).astype('f8') if s.T[k] else np.zeros(s.X.shape[1])
            for k in ks:
                q=[k]
                while q:
                    t=q.pop()
                    if t in s.T and len(s.T[t])>s.HI: n=s.n; s.split(t); q+=[t]+[u for u in range(n+1,s.n+1) if u in s.T]
            for k in ks:
                if k in s.T and len(s.T[k])<s.LO and len(s.T)>1:
                    if s.T[k]:
                        p0=next(iter(s.T[k])); s.rem(p0); s.ins(p0)
                    else: del s.T[k],s.S[k]; g=s.ar.pop(k); s.A[g].discard(k); (s.A[g] or s.A.pop(g)); s.ev.append(('dissolve',k))
        return mv
