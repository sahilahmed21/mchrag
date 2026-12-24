"""HNSW as an incremental index: arrival order random vs topic; plus flat-scan latency."""
import sys,time; from common import *
n=sys.argv[1]; X,Q,g=load(n,''); N=len(X); faiss.omp_set_num_threads(1); E=topk(X,Q); rng=np.random.default_rng(0); o=rng.permutation(N)
km=faiss.Kmeans(X.shape[1],40,niter=10,spherical=True,seed=1); km.train(X); a=(X@nrm(km.centroids).T).argmax(1); tp=o[np.argsort(rng.permutation(40)[a[o]],kind='stable')]
f=faiss.IndexFlatIP(X.shape[1]); f.add(X); t=time.time(); [f.search(q[None],10) for q in Q[:200]]; fl=5*(time.time()-t); st=faiss.cvar.hnsw_stats
for nm,od in (('random',o),('topic',tp)):
    h=faiss.IndexHNSWFlat(X.shape[1],16,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=100; h.add(X[od[:N//2]]); t=time.time(); h.add(X[od[N//2:]]); ins=1e3*(time.time()-t)/(N-N//2); r=[]
    for ef in (20,40,80,160,320):
        h.hnsw.efSearch=ef; st.reset(); t=time.time(); I=np.concatenate([h.search(q[None],10)[1] for q in Q[:200]]); r.append(f'ef{ef}: {100*st.ndis/200/N:.1f}% scan, agree {score(od[I],g[:200],E[:200])[1]:.3f}, {5*(time.time()-t):.2f}ms')
    print(n,'HNSW',nm,f'insert {ins:.2f}ms | flat {fl:.2f}ms/q |',' ; '.join(r),flush=True)
