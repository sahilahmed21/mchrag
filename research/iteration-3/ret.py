"""Equal-conditions retrieval: every embedding model alone AND with the same keyword engine (FTS5, reciprocal rank fusion k=60). SciDocs query = a paper title, relevant = papers it cites (the 'related papers' task).
usage: ret.py W beir ds emb|score [model]"""
import sys,glob,re,sqlite3,os,numpy as np,pyarrow.parquet as pq; W,B,ds,mode=sys.argv[1:5]; sys.path.insert(0,W+'/exp')
rd=lambda k:pq.read_table(sorted(glob.glob(f'{B}/{ds}/{k}'))[0]); c=rd('corpus/*.parquet'); q=rd('queries/test.parquet'); r=rd('qrels/test.parquet').to_pydict(); g={}
for a,b,s in zip(r['query_id'],r['corpus_id'],r['score']):
    if s>0: g.setdefault(a,set()).add(b)
ci=c['_id'].to_pylist(); qi=q['_id'].to_pylist(); rng=np.random.default_rng(0); qs=[i for i,x in enumerate(qi) if x in g]; qs=sorted(rng.choice(qs,min(300,len(qs)),False)); gold=set().union(*[g[qi[i]] for i in qs]); keep=np.arange(len(ci))
if len(ci)>6000: G=[i for i,x in enumerate(ci) if x in gold]; rest=np.setdiff1d(keep,G); keep=np.sort(np.concatenate([G,rng.choice(rest,6000-len(G),False)]))
ti=c['title'].to_pylist(); tx=c['text'].to_pylist(); txt=[(ti[i] or '')+'\n'+tx[i] for i in keep]; ci=[ci[i] for i in keep]; qt=q['text'].to_pylist(); Q=[(qi[i],qt[i]) for i in qs]; P=f'{W}/d3/r_{ds}'
if mode=='emb':
    from ox import *; n=sys.argv[5]; m=Ox(f'{W}/m/{n}',n=='bge',th=9); np.save(f'{P}_{n}_q.npy',m.enc([('Represent this sentence for searching relevant passages: ' if n=='bge' else '')+t for _,t in Q])); np.save(f'{P}_{n}_c.npy',m.enc(txt)); print('DONE',ds,n,len(txt),flush=True); sys.exit()
nz=lambda v:v/np.linalg.norm(v,axis=1,keepdims=True); from model2vec import StaticModel; m=StaticModel.from_pretrained('minishlab/potion-base-8M'); R={'potion':nz(m.encode([t for _,t in Q]))@nz(m.encode(txt)).T}
for n in ('mini','bge'):
    if os.path.exists(f'{P}_{n}_c.npy'): R[n]=np.load(f'{P}_{n}_q.npy')@np.load(f'{P}_{n}_c.npy').T
R['cohere (paid)']=nz(np.stack(q['emb'].to_numpy()[qs]).astype('f4'))@nz(np.stack([np.asarray(c['emb'][int(i)].as_py(),'f4') for i in keep])).T
SW=set('a an the of and or in on for to with by from at as is are was were be been do does did can could that this these those it its what which who how why when where not no'.split())
db=sqlite3.connect(':memory:'); db.execute("create virtual table f using fts5(t,tokenize='porter unicode61')"); db.executemany('insert into f(rowid,t) values(?,?)',list(enumerate(txt,1)))
def kw(t): w=[x for x in re.findall(r'\w+',t.lower()) if x not in SW] or re.findall(r'\w+',t); return [x[0]-1 for x in db.execute('select rowid from f where f match ? order by rank limit 50',(' OR '.join(f'"{x}"' for x in w),))]
L={'keywords only':[kw(t) for _,t in Q]}
def rrf(a,b):
    s={}
    for l in (a,b):
        for i,x in enumerate(l): s[int(x)]=s.get(int(x),0)+1/(60+i)
    return sorted(s,key=s.get,reverse=True)
for k,s in R.items(): L[k]=[np.argsort(-x)[:50] for x in s]; L[k+' + keywords']=[rrf(a,b) for a,b in zip(L[k],L['keywords only'])]
S={}
for k,l in L.items():
    v=[]
    for (i,_),x in zip(Q,l): h=[ci[j]!=i and ci[j] in g[i] for j in x[:10]]; v.append(sum(z/np.log2(j+2) for j,z in enumerate(h))/sum(1/np.log2(j+2) for j in range(min(10,len(g[i])))))
    S[k]=np.array(v)
base=S.get('bge + keywords',S['potion + keywords']); b=np.random.default_rng(1).integers(0,len(Q),(2000,len(Q)))
print(ds,'docs',len(ci),'queries',len(Q))
for k,v in sorted(S.items(),key=lambda z:-z[1].mean()): d=(v-base)[b].mean(1); print(f'  {k:26s} nDCG@10 {v.mean():.3f}  vs bge+keywords {v.mean()-base.mean():+.3f} [{np.quantile(d,.025):+.3f},{np.quantile(d,.975):+.3f}]')
