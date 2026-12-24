import sys,glob,re,sqlite3,os,json,numpy as np,pyarrow.parquet as pq; W,B=sys.argv[1:3]; mode=sys.argv[3]
def rd(k): return [t for p in sorted(glob.glob(f'{B}/{k}')) for t in [pq.read_table(p)]]
c=rd('corpus/*.parquet')[0]; cn=c.column_names; ci=c['_id'].to_pylist(); txt=[a+'\n'+b for a,b in zip(c['title'].to_pylist(),c['text'].to_pylist())]
q=rd('queries/test.parquet')[0]; r=rd('qrels/test.parquet')[0].to_pydict(); g={}
for a,b,s in zip(r['query_id'],r['corpus_id'],r['score']):
    if s>0: g.setdefault(a,set()).add(b)
Q=[(i,t) for i,t in zip(q['_id'].to_pylist(),q['text'].to_pylist()) if i in g]
PRE='Represent this sentence for searching relevant passages: '
if mode=='emb':
    from ox import *; n=sys.argv[4]; m=Ox(f'{W}/m/{n}',n=='bge'); np.save(f'{W}/data/sf_{n}_q.npy',m.enc([(PRE if n=='bge' else '')+t for _,t in Q])); np.save(f'{W}/data/sf_{n}_c.npy',m.enc(txt)); print('DONE',n); sys.exit()
from model2vec import StaticModel; m=StaticModel.from_pretrained('minishlab/potion-base-8M'); nz=lambda v:v/np.linalg.norm(v,axis=1,keepdims=True); runs={'potion':nz(m.encode([t for _,t in Q]))@nz(m.encode(txt)).T}
for n in ('mini','bge'):
    if os.path.exists(f'{W}/data/sf_{n}_c.npy'): runs[n]=np.load(f'{W}/data/sf_{n}_q.npy')@np.load(f'{W}/data/sf_{n}_c.npy').T
db=sqlite3.connect(':memory:'); db.execute("create virtual table f using fts5(t,tokenize='porter unicode61')"); db.executemany('insert into f(rowid,t) values(?,?)',list(enumerate(txt,1)))
L={k:[list(np.argsort(-s)[:50]) for s in v] for k,v in runs.items()}
L['fts5']=[[x[0]-1 for x in db.execute('select rowid from f where f match ? order by rank limit 50',(' OR '.join(f'"{w}"' for w in re.findall(r'\w+',t)),))] for _,t in Q]
def rrf(a,b):
    s={}
    for l in (a,b):
        for i,d in enumerate(l): s[d]=s.get(d,0)+1/(60+i)
    return sorted(s,key=s.get,reverse=True)
for k in list(runs): L[k+'+fts5']=[rrf(a,b) for a,b in zip(L[k],L['fts5'])]
for k,l in L.items():
    R=[];N=[]
    for (i,_),x in zip(Q,l): h=[ci[d] in g[i] for d in x[:10]]; R.append(sum(h)/len(g[i])); N.append(sum(v/np.log2(j+2) for j,v in enumerate(h))/sum(1/np.log2(j+2) for j in range(min(10,len(g[i])))))
    print(f'{k:12s} recall@10 {np.mean(R):.3f} nDCG@10 {np.mean(N):.3f}')
