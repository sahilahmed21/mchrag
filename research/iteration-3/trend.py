"""Trends. (a) false alarms of rules on a stream with NO trends (dates shuffled); (b) do flagged topics keep their higher share afterwards?
Share = topic papers / all papers, recent 4 weeks vs previous 12. usage: trend.py emb K"""
import sys,json; from bench import *; from scipy.stats import binomtest,poisson
e,K,scale=sys.argv[1],int(sys.argv[2]),1; D=e.rsplit('/',1)[0]; X=np.load(e).astype('f4'); N=len(X); d=json.load(open(D+'/six.json'))['papers']; ids=json.load(open(D+'/six_ids.json')); wk=np.unique([d[i]['date'][:10] for i in ids],return_inverse=True)[1]; W=wk.max()+1
n0=N//4; m=Budget(X,K=K,init=np.arange(n0))
for i in range(n0,N):
    m.ins(i)
    if i%200==199: m.tidy()
w=np.unique(m.lab(N),return_inverse=True)[1]; k=w.max()+1
def table(wk): C=np.zeros((k,W),int); np.add.at(C,(w,wk),1); return C
def bh(p,q=.1): o=np.argsort(p); r=p[o]<=q*np.arange(1,len(p)+1)/len(p); z=np.zeros(len(p),bool); z[o[:(np.where(r)[0].max()+1) if r.any() else 0]]=True; return z
def flags(C,t):
    a=C[:,t-4:t].sum(1); b=C[:,t-16:t-4].sum(1); A,B=a.sum(),b.sum(); g=(a/A)/np.maximum(b/B,1e-9)
    # conditional binomial test: given a+b, is the recent part larger than A/(A+B)?
    from scipy.stats import binom; p=np.where(a+b>0,binom.sf(a-1,a+b,A/(A+B)),1.); return {'growth>25% (naive)':(g>1.25)&(a>=3),'growth>50% (naive)':(g>1.5)&(a>=3),'binomial+FDR 10%':bh(p),'binomial+FDR+growth>25%':bh(p)&(g>1.25)},g
r=np.random.default_rng(0); real,null={},{}
def ev(wk,out):
    C=table(wk)
    for t in range(20,W-8,4):
        F,g=flags(C,t); fut=C[:,t:t+8].sum(1)/C[:,t:t+8].sum(); base=C[:,t-16:t-4].sum(1)/C[:,t-16:t-4].sum()
        for n,f in F.items(): out.setdefault(n,[]).append((f.sum(),((fut>1.1*base)&f).sum()))
ev(wk,real)
for s in range(5): ev(r.permutation(wk),null)
print('K',k,'papers/topic/4wk %.1f'%(N/W*4/k))
for n in real: a,b=np.array(real[n]),np.array(null[n]); print(f'  {n:26s} flagged/check: real {a[:,0].mean():.1f}, no-trend data {b[:,0].mean():.1f} | still above old share 8 weeks later: real {a[:,1].sum()/max(1,a[:,0].sum()):.0%}, no-trend {b[:,1].sum()/max(1,b[:,0].sum()):.0%}')
