import sys,re,json; from bench import *; W=sys.argv[1]
# revisions: v1 vs latest text
X=np.load(W+'/data/bge.npy').astype('f4'); ids=json.load(open(W+'/data/ids.json')); ix={re.sub(r'v\d+$','',k):i for i,k in enumerate(ids)}; V1=np.load(W+'/d3/v1_bge.npy'); vi=json.load(open(W+'/d3/v1_ids.json')); j=np.array([ix[re.sub(r'v\d+$','',k)] for k in vi]); s=(V1*X[j]).sum(1)
lb=km(X,150); C=nrm(np.stack([X[lb==t].sum(0) for t in range(150)])); ch=(V1@C.T).argmax(1)!=(X[j]@C.T).argmax(1); d=json.load(open(W+'/data/arxiv.json')); o=json.load(open(W+'/d3/v1.json')); same_t=np.array([o[k]['abs']==d[ids[i]]['abs'] and o[k]['title']==d[ids[i]]['title'] for k,i in zip(vi,j)])
print(f'revised papers {len(j)}: text unchanged {same_t.mean():.0%}; similarity v1-latest median {np.median(s):.3f}, 5th pct {np.quantile(s,.05):.3f}; nearest topic changes for {ch.mean():.0%}')
print('share of last-4-month papers with a v2 or later: %.0f%%'%(100*np.mean([not k.endswith('v1') for k in ids])))
# near-duplicates under different ids
I=faiss.IndexFlatIP(384); I.add(X); D_,N_=I.search(X,2); print('near-duplicates (different id): cos>0.98: %d, cos>0.96: %d of %d'%((D_[:,1]>.98).sum(),(D_[:,1]>.96).sum(),len(X))); k=np.argsort(-D_[:,1])[:6:2]; [print('    ',round(float(D_[i,1]),3),d[ids[i]]['title'][:60],'||',d[ids[N_[i,1]]]['title'][:60]) for i in k]
