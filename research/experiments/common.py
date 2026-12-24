import json,numpy as np,faiss
from mch import *
D=__file__.rsplit('/',2)[0]+'/data/'
def load(n,tag='small_'):
    X=np.load(f'{D}{tag}{n}_c.npy'); Q=np.load(f'{D}{tag}{n}_q.npy'); c=json.load(open(f'{D}{n}_corpus.json')); q=json.load(open(f'{D}{n}.json'))
    if n=='musique':
        ix={(x['title'],x['text']):i for i,x in enumerate(c)}; g=[{ix[(p['title'],p.get('paragraph_text',p.get('text')))] for p in x['paragraphs'] if p['is_supporting']} for x in q]
    else:
        ix={x['title']:i for i,x in enumerate(c)}; g=[{ix[t] for t,_ in x['supporting_facts']} for x in q]
    return X.astype('f4'),Q.astype('f4'),g
def topk(X,Q,k=10,ids=None):
    f=faiss.IndexFlatIP(X.shape[1]); f.add(X if ids is None else X[ids]); I=f.search(Q,k)[1]; return I if ids is None else np.asarray(ids)[I]
def score(res,gold,exact,k=5):                       # gold recall@k, agreement with flat top-10
    g=np.mean([len(set(r[:k])&t)/len(t) for r,t in zip(res,gold)]); a=np.mean([len(set(r)&set(e))/len(e) for r,e in zip(res,exact)]); return g,a
def run(t,Q,W):
    o=[t.query(q,10,W) for q in Q]; return [r for r,_ in o],np.mean([c for _,c in o])
class IVF:                                           # nearest-centroid assignment, spherical k-means trained on `ids`
    def __init__(s,X,ids,nlist,seed=0):
        km=faiss.Kmeans(X.shape[1],nlist,niter=15,spherical=True,seed=seed,min_points_per_centroid=1); km.train(X[ids]); s.C=nrm(km.centroids); s.X=X; s.L=[[] for _ in range(nlist)]; s.add(ids)
    def add(s,ids):
        for i,a in zip(ids,(s.X[ids]@s.C.T).argmax(1)): s.L[a].append(i)
    def query(s,q,k,np_):
        p=np.argsort(-(s.C@q))[:np_]; ids=np.array([i for j in p for i in s.L[j]],int); sc=s.X[ids]@q; return ids[np.argsort(-sc)[:k]],len(ids)+len(s.C)
def ivfrun(v,Q,p): o=[v.query(q,10,p) for q in Q]; return [r for r,_ in o],np.mean([c for _,c in o])
_load=load
def load(n,tag='small_'):
    import os
    if n not in('scifact','fiqa','fiqa12','musique5'): return _load(n,tag)
    f=f'{D}{n}.npz'
    if not os.path.exists(f):
        import pyarrow.parquet as pq,glob
        rd=lambda k:[pq.read_table(p).to_pydict() for p in sorted(glob.glob(f'{D}beir/{n}/{k}'))]
        def cat(k,c): return [v for t in rd(k) for v in t[c]]
        ci=cat('corpus/*.parquet','_id'); X=np.asarray(cat('corpus/*.parquet','emb'),'f4'); qi=cat('queries/test.parquet','_id'); Q=np.asarray(cat('queries/test.parquet','emb'),'f4')
        r=rd('qrels/test.parquet')[0]; g={}
        for a,b,s in zip(r['query_id'],r['corpus_id'],r['score']):
            if s>0: g.setdefault(a,set()).add(b)
        ix={x:i for i,x in enumerate(ci)}; keep=[i for i,x in enumerate(qi) if x in g]
        G=[','.join(str(ix[b]) for b in g[qi[i]]) for i in keep]; np.savez(f,X=nrm(X),Q=nrm(Q[keep]),G=np.array(G))
    z=np.load(f); return z['X'],z['Q'],[set(map(int,s.split(','))) for s in z['G']]
