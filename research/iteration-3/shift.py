"""Ablation of the budget map: assign only / + weekly tidy / + tidy + split-merge. Two streams: the normal one, and one where a new field (biology, economics, maths) is followed at 60%."""
import sys; from bench import *; D,emb,K=sys.argv[1],sys.argv[2],int(sys.argv[3]); A=np.load(f'{D}/six_{emb}.npy').astype('f4')[:12000]; B=np.load(f'{D}/other_{emb}.npy').astype('f4'); r=np.random.default_rng(0)
class Tidy(Budget):
    def tidy(s): return Map3.tidy(s)
for name in ('normal','new field'):
    if name=='normal': X=A; new=np.zeros(len(X),bool)
    else:
        h=7200; late=np.r_[np.arange(h,12000),12000+np.arange(len(B))]; o=np.r_[np.arange(h),r.permutation(late)]; X=np.concatenate([A,B])[o]; new=o>=12000
    N=len(X); nn=neigh(X); ref=km(X,K); rows=[]
    for v in ('assign only','+ tidy','+ tidy + split/merge','+ tidy + split/merge (margin 1)'):
        m=(Tidy if v=='+ tidy' else Budget)(X,K=K,init=np.arange(3000),margin=1.0 if 'margin 1' in v else 1.5); mv=[]
        for i in range(3000,N):
            m.ins(i)
            if i==7199: h0=m.lab(N)
            if v!='assign only' and i%600==599: mv.append(m.tidy()/i)
        w=m.lab(N); f=lambda z,q:float((z[nn[q]]==z[q][:,None]).mean()); al=np.ones(N,bool)
        print(f"{emb} K={K} {name:9s} {v:34s} neighbours {f(w,al):.3f} (batch k-means {f(ref,al):.3f})"+(f" | new-field papers {f(w,new):.3f} (batch {f(ref,new):.3f}), topics mostly new field {sum(new[list(s)].mean()>.5 for s in m.T.values())} (batch {sum(new[ref==j].mean()>.5 for j in range(K) if (ref==j).any())})" if new.any() else '')+f" | kept {kept(h0,w):.0%} | moved/tidy {np.mean(mv or [0]):.1%} | events {len(m.ev)} | largest {max(map(len,m.T.values()))}",flush=True)
