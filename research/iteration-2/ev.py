import sys,json,time,collections; from map2 import *; import faiss; faiss.omp_set_num_threads(2)
D,emb=sys.argv[1:3]; mf,tp,mg,HI=float(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6]); center=False; X=np.load(f'{D}/{emb}.npy').astype('f4'); N=len(X); d=json.load(open(D+'/arxiv.json')); ids=json.load(open(D+'/ids.json')); cat=[d[k]['cat'] for k in ids]
if center: X=nrm(X-X[:2000].mean(0)).astype('f4')
def pur(gs): return np.mean([cat[a]==cat[b] for g in gs for a in g for b in g if a<b])
def coh(gs): return np.mean([ (X[g]@nrm(X[g].sum(0))).mean() for g in gs])
I=faiss.IndexFlatIP(X.shape[1]); I.add(X); nn=I.search(X,11)[1][:,1:]
def nnk(gs):
    w=np.zeros(N,int)
    for j,g in enumerate(gs): w[g]=j
    return (w[nn]==w[:,None]).mean()
wk0=540; t0=time.time(); m=Map(X,HI=HI,minfrac=mf); moved=[]
for p in range(N//2):
    m.ins(p)
    if tp and p%wk0==0: m.tidy(tp,mg)
base={t:set(s) for t,s in m.T.items()}; S0=dict(base); wk=540; log=[]; p=N//2
while p<N:
    e=min(N,p+wk); ev0=len(m.ev)
    for q in range(p,e): m.ins(q)
    if tp: moved.append(m.tidy(tp,mg)/e)
    p=e; n0=len(m.T); st=[t for t,s in m.T.items() if t not in base or len(s&base[t])/len(s|base[t])<.8]; new=[t for t in m.T if t not in base]
    log.append((len(st),n0,len(new))); 
    for t in st: base[t]=set(m.T[t])
dt=time.time()-t0; m.check(range(N)); G=[sorted(s) for s in m.T.values()]; k=len(G)
km=faiss.Kmeans(X.shape[1],k,niter=20,spherical=True,seed=0,min_points_per_centroid=1); km.train(X); a=(X@nrm(km.centroids).T).argmax(1); K=[list(np.where(a==j)[0]) for j in range(k)]; K=[g for g in K if g]
r=np.random.default_rng(0).permutation(a); Rn=[list(np.where(r==j)[0]) for j in range(k)]
ar=[sorted(x for t in s for x in m.T[t]) for s in m.A.values()]
print(f"{emb} minfrac {mf} tidy {tp} margin {mg} HI {HI}: moved/wk {np.mean(moved or [0]):.1%} | topics {k} sizes {min(map(len,G))}/{int(np.median([len(g) for g in G]))}/{max(map(len,G))} areas {len(m.A)} | same-category map {pur(G):.2f} kmeans {pur(K):.2f} random {pur([g for g in Rn if g]):.2f} areas {pur(ar):.2f} | 10-NN in same topic: map {nnk(G):.2f} kmeans {nnk(K):.2f} | kmeans size max {max(map(len,K))} | weekly relabel {np.mean([x/n for x,n,_ in log]):.1%} of topics (max {max(x/n for x,n,_ in log):.1%}), new topics/week {np.mean([c for *_,c in log]):.0f}, labels total {sum(x for x,*_ in log)} vs recluster {sum(n for _,n,_ in log)} | {1e3*dt/N:.2f} ms/paper")
json.dump(dict(G=G,K=[list(map(int,g)) for g in K]),open(f"{D}/g_{emb}_{mf}_{tp}_{mg}_{HI}.json",'w'))
