"""Emergence, fair version: concept = a real title phrase used by 40-150 papers with high topical focus. All its papers are hidden until week 10. Phrase detector vs map births vs neighbour bursts."""
import sys,json,datetime as dt; from bench import *; from scipy.stats import binom; from sklearn.feature_extraction.text import CountVectorizer
W,seed=sys.argv[1],int(sys.argv[2]); D=W+'/d3'; X=np.load(D+'/dense_potion.npy').astype('f4'); d=json.load(open(D+'/dense.json')); ids=json.load(open(D+'/dense_ids.json')); t0=dt.date(2026,7,29); wk=np.array([(dt.date.fromisoformat(d[i]['date'][:10])-t0).days//7 for i in ids]); r=np.random.default_rng(seed)
TP=r'(?u)\b[a-zA-Z][\w\-]+\b'; cv=CountVectorizer(ngram_range=(2,3),min_df=25,max_df=.05,binary=True,stop_words='english',token_pattern=TP); T=cv.fit_transform([d[i]['title'] for i in ids]).tocsc(); v=cv.get_feature_names_out(); M=cv.transform([d[i]['title']+' . '+d[i]['abs'] for i in ids]).tocsc(); n=np.asarray(M.sum(0)).ravel(); Xc=nrm(X-X.mean(0))
foc=np.array([((np.linalg.norm(Xc[M[:,j].nonzero()[0]].sum(0))**2)-n[j])/(n[j]*(n[j]-1)) for j in range(len(v))]); late=np.asarray(M[wk>=10].sum(0)).ravel(); cand=np.where((n>=40)&(n<=150)&(late>=20)&(foc>.2))[0]; con=r.choice(cand,min(10,len(cand)),False); print('seed',seed,'candidates',len(cand),'| planted:',[v[j] for j in con])
own={int(j):set(M[:,j].nonzero()[0].tolist()) for j in con}; hid=np.zeros(len(X),bool); [hid.__setitem__(list(s),True) for s in own.values()]; keep=np.where(~hid|(wk>=10))[0]; pos={int(p):i for i,p in enumerate(keep)}; own={j:{pos[p] for p in s if p in pos} for j,s in own.items()}; X=X[keep]; wk=wk[keep]; M=M[keep].tocsr(); N=len(X)
hit={}
for t in range(10,20):
    R=(wk>max(9,t-4))&(wk<=t); P=(wk<=t)&~R; a=np.asarray(M[R].sum(0)).ravel(); b=np.asarray(M[P].sum(0)).ravel(); p=binom.sf(a-1,a+b,R.sum()/(R.sum()+P.sum())); o=np.argsort(p); ok=p[o]<=.01*np.arange(1,len(p)+1)/len(p); fl=set(o[:np.where(ok)[0].max()+1].tolist()) if ok.any() else set()
    for j in own:
        if j in fl and a[j]>=8 and j not in hit: hit[j]=t-9
print('  phrase detector: found %d/%d, weeks after first paper: %s'%(len(hit),len(own),sorted(hit.values())),flush=True)
n0=int((wk<4).sum())
for kind in ('budget K=150','budget K=400','size64'):
    m=Map3(X,HI=64) if kind=='size64' else Budget(X,K=int(kind[9:]),init=np.arange(n0)); got={}
    for i in range(0 if kind=='size64' else n0,N):
        m.ins(i)
        if i==N-1 or wk[i]!=wk[i+1]:
            m.tidy()
            if wk[i]>=10:
                for j,s in own.items():
                    now=[p for p in s if wk[p]<=wk[i]]
                    if j not in got and len(now)>=8:
                        t,c=np.unique([m.of[p] for p in now],return_counts=True)
                        if any(2*x/(len(m.T[int(q)])+len(now))>=.5 for q,x in zip(t,c)): got[j]=int(wk[i])-9
    print(f'  map births, {kind}: own topic for {len(got)}/{len(own)}, weeks {sorted(got.values())}',flush=True)
