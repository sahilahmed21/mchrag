"""Emerging terms: 1-3 word phrases whose share of papers in the recent window beats their past share (binomial test, FDR). usage: terms.py file recent_weeks end_week(-1=last) plant(0/1)"""
from bench import *
import sys,json,datetime as dt,numpy as np; from sklearn.feature_extraction.text import CountVectorizer; from scipy.stats import binom
W,f,rw,plant=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); d=json.load(open(f'{W}/d3/{f}.json')); d=d.get('papers',d); ids=json.load(open(f'{W}/d3/{f}_ids.json')); D=[dt.date.fromisoformat(d[i]['date'][:10]) for i in ids]; wk=np.array([(x-min(D)).days//7 for x in D]); T=wk.max()
cv=CountVectorizer(ngram_range=(1,3),min_df=8,max_df=.1,binary=True,stop_words='english',token_pattern=r'(?u)\b[a-zA-Z][\w\-]+\b',dtype=np.int32); M=cv.fit_transform([d[i]['title']+' . '+d[i]['abs'] for i in ids]).tocsr(); v=cv.get_feature_names_out(); Mt=CountVectorizer(ngram_range=(1,3),binary=True,vocabulary=cv.vocabulary_,stop_words='english',token_pattern=r'(?u)\b[a-zA-Z][\w\-]+\b').transform([d[i]['title'] for i in ids]).tocsr(); r=np.random.default_rng(0)
def run(M,wk,T,q=.01):
    R=(wk>T-rw)&(wk<=T); P=wk<=T-rw; a=np.asarray(M[R].sum(0)).ravel(); b=np.asarray(M[P].sum(0)).ravel(); p=binom.sf(a-1,a+b,R.sum()/(R.sum()+P.sum())); o=np.argsort(p); ok=p[o]<=q*np.arange(1,len(p)+1)/len(p); n=np.where(ok)[0].max()+1 if ok.any() else 0
    s=o[:n]; g=(a[s]/R.sum())/np.maximum(b[s]/P.sum(),1e-9); s=s[(g>2)&(a[s]>=8)]; g=(a[s]/R.sum())/np.maximum((b[s]+.5)/P.sum(),1e-9); return s,g,a,b,R
Xp=np.load(f'{W}/d3/{f}_potion.npy').astype('f4'); mu=Xp.mean(0); Xc=nrm(Xp-mu).astype('f4')
def focus(s,M,R):                                        # how alike are the recent papers using this phrase? mean pairwise cosine of centred vectors; style words score near 0
    out=[]
    for t in s: i=np.where(R)[0][M[R][:,t].toarray().ravel()>0]; n=len(i); q=np.linalg.norm(Xc[i].sum(0))**2; out.append((q-n)/(n*(n-1)))
    return np.array(out)
def dedupe(s,M,R):                                       # one entry per idea: drop terms whose recent papers mostly overlap a stronger term
    keep=[]; Z=M[R][:,s].toarray().astype(bool) if len(s) else None
    for i in range(len(s)):
        if all((Z[:,i]&Z[:,j]).sum()<.4*min(Z[:,i].sum(),Z[:,j].sum()) for j in keep): keep.append(i)
    return keep
s,g,a,b,R=run(M,wk,T); fo=focus(s,M,R); n0=len(s); tt=np.asarray(Mt[R].sum(0)).ravel()[s]; z=(fo>.12)&(tt>=3)&(tt>=.2*a[s]); print('  focus of flagged phrases: quantiles',np.round(np.quantile(fo,[.1,.5,.9]),3),'kept',z.sum(),'of',n0,'| dropped e.g.',[v[t] for t in s[~z][:8]]); s=s[z]; g=g[z]; o=np.argsort(-g*np.log(a[s])); s=s[o]; g=g[o]; k=dedupe(s,M,R); nul=[len(run(M,r.permutation(wk),T)[0]) for _ in range(3)]
print(f'{f}: papers {len(ids)}, weeks {T+1}, phrases {len(v)} | emerging phrases {len(s)}, after merging overlaps {len(k)} | on shuffled dates {nul}')
for i in k[:14]: print(f'    {v[s[i]]}: {b[s[i]]} before, {a[s[i]]} in last {rw} weeks ({g[i]:.1f}x)')
if plant:
    X=np.load(f'{W}/d3/{f}_potion.npy').astype('f4'); q=faiss.Kmeans(256,900,niter=8,spherical=True,seed=0,min_points_per_centroid=1); q.train(X); c=(X@nrm(q.centroids).T).argmax(1); C=nrm(np.stack([X[c==j].sum(0) for j in range(900)])); t=np.array([(X[c==j]@C[j]).mean() for j in range(900)]); sz=np.bincount(c,minlength=900); late=np.bincount(c[wk>=10],minlength=900)
    for sd in range(3):
        con=np.random.default_rng(sd).choice(np.where((late>=25)&(sz<=90)&(t>np.quantile(t,.6)))[0],20,False); keep=~np.isin(c,con)|(wk>=10); M2=M[keep]; w2=wk[keep]; c2=c[keep]; out=[]
        for T2 in (10,11,12,13):
            s,g,a,b,R=run(M2,w2,T2); rec=M2[R][:,s].toarray().astype(bool); cr=c2[R]; hit={x for x in con for j in range(len(s)) if (cr[rec[:,j]]==x).mean()>=.4}; out.append(f'{T2-9}wk {len(hit)}/20 ({len(s)} phrases)')
        print('  planted concepts found, seed',sd,'|',', '.join(out),flush=True)
