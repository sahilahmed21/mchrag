"""Trends at real density: 20 full weeks. recent 4 weeks vs previous 8; follow-up 4 weeks. Null = arrival weeks shuffled. usage: trend2.py emb K"""
import sys,json; from bench import *; from scipy.stats import binom; import datetime as dt
e,K=sys.argv[1],int(sys.argv[2]); D=e.rsplit('/',1)[0]; X=np.load(e).astype('f4'); N=len(X); d=json.load(open(D+'/dense.json')); ids=json.load(open(D+'/dense_ids.json')); t0=dt.date(2026,7,29); wk=np.array([(dt.date.fromisoformat(d[i]['date'][:10])-t0).days//7 for i in ids]); W=wk.max()+1
n0=N//4; m=Budget(X,K=K,init=np.arange(n0)); import time; T=time.time()
for i in range(n0,N):
    m.ins(i)
    if wk[i]!=wk[i-1]: m.tidy()
T=time.time()-T; w=np.unique(m.lab(N),return_inverse=True)[1]; k=w.max()+1; np.save(D+f'/dense_lab{K}.npy',w)
def table(wk): C=np.zeros((k,W),int); np.add.at(C,(w,wk),1); return C
def bh(p,q=.1): o=np.argsort(p); r=p[o]<=q*np.arange(1,len(p)+1)/len(p); z=np.zeros(len(p),bool); z[o[:(np.where(r)[0].max()+1) if r.any() else 0]]=True; return z
def flags(C,t):
    a=C[:,t-4:t].sum(1); b=C[:,t-12:t-4].sum(1); A,B=a.sum(),b.sum(); g=(a/A)/np.maximum(b/B,1e-9); p=binom.sf(a-1,a+b,A/(A+B)); f=bh(p); return {'share growth > 25%':g>1.25,'share growth > 40%':g>1.4,'binomial test + FDR 10%':f,'both: FDR and growth > 25%':f&(g>1.25)},g
def ev(wk,out):
    C=table(wk)
    for t in range(12,W-3):
        F,g=flags(C,t); fut=C[:,t:t+4].sum(1)/C[:,t:t+4].sum(); base=C[:,t-12:t-4].sum(1)/C[:,t-12:t-4].sum()
        for n,f in F.items(): out.setdefault(n,[]).append((f.sum(),((fut>1.1*base)&f).sum()))
r=np.random.default_rng(0); real,null={},{}; ev(wk,real); [ev(r.permutation(wk),null) for _ in range(5)]
print('K',k,'papers/topic/4wk %.0f'%(N/W*4/k),'map time %.0fs for %d papers'%(T,N-n0),'weekly totals',np.bincount(wk).tolist())
for n in real: a,b=np.array(real[n]),np.array(null[n]); print(f'  {n:28s} flagged per check: real {a[:,0].mean():.1f}, no-trend {b[:,0].mean():.1f} | share still up in next 4 weeks: real {a[:,1].sum()/max(1,a[:,0].sum()):.0%}, no-trend {b[:,1].sum()/max(1,b[:,0].sum()):.0%}')
C=table(wk); F,g=flags(C,W); f=F['both: FDR and growth > 25%']; from collections import Counter
import re; stop=set('the of and for in to a with on from via by an is are using based towards toward model models large language learning llm llms agents agent agentic ai how what when can beyond through under it not as at'.split())
def words(s): return Counter(x for i in s for x in set(re.findall(r'[a-z][a-z\-]{2,}',d[ids[i]]['title'].lower())) if x not in stop)
allw=words(range(N))
for j in np.argsort(-g*f)[:min(8,f.sum())]: s=np.where(w==j)[0]; c=words(s); print('   now:',[x for x,_ in sorted(c.items(),key=lambda z:-z[1]*np.log(N/allw[z[0]]))[:5]],f'+{100*(g[j]-1):.0f}%',C[j,-12:].tolist())
