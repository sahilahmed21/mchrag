"""Two-year stream: does a topic id keep meaning the same thing? At each quarter compare every surviving topic's centroid with ALL topics' centroids at the start (after warm-up).
'own' = its nearest starting topic is itself. usage: drift.py emb.npy kind K"""
import sys,json; from bench import *; e,kind,K=sys.argv[1],sys.argv[2],int(sys.argv[3]); D=e.rsplit('/',1)[0]; X=np.load(e).astype('f4'); N=len(X); d=json.load(open(D+'/six.json'))['papers']; ids=json.load(open(D+'/six_ids.json')); wkno=np.array([int(w) for w in np.unique([d[i]['date'][:10] for i in ids],return_inverse=True)[1]])
n0=N//4; mk=(lambda:Budget(X,K=K,init=np.arange(n0))) if kind!='size' else (lambda:Map3(X,HI=K)); m=mk()
if kind=='size':
    for i in range(n0): m.ins(i)
m.now=wkno[n0]; S0={t:m.C[t].copy() for t in m.T}; M0={t:set(v) for t,v in m.T.items()}; k0=np.array(sorted(S0)); B=np.stack([S0[t] for t in k0]); G=B@B.T; np.fill_diagonal(G,-1); sib=np.median(G.max(1)); snap=S0; q=(N-n0)//6; tr=[]
for i in range(n0,N):
    m.now=wkno[i]; m.ins(i) if kind!='frozen' else None
    if kind=='frozen': j=int((B@X[i]).argmax()); 
    if i%200==199 and kind!='frozen': m.tidy()
    if (i-n0)%q==q-1:
        a=[t for t in k0 if t in m.T]; Z=np.stack([m.C[t] for t in a])@B.T; own=k0[Z.argmax(1)]==np.array(a); self_=np.array([m.C[t]@S0[t] for t in a]); from collections import Counter; c=Counter(x[1] for x in m.ev)
        tr.append(f"{(i-n0+1)/(N-n0):.0%}: alive {len(a)}/{len(k0)}, still itself {own.mean():.0%}, sim to start med {np.median(self_):.3f} p10 {np.quantile(self_,.1):.3f}, topics {len(m.T)}, events {dict(c)}")
nn=neigh(X); w=m.lab(N); print(kind,K,'| neighbour-topic sim at start %.3f'%sib,'| nn %.3f vs kmeans %.3f'%(same(w,nn),same(km(X,len(m.T)),nn))); print('\n'.join('   '+x for x in tr))
