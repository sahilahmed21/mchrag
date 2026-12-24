"""Personalised feed without any user data: an AUTHOR stands in for a reader. Saved = their papers in the first part; target = their papers in the last part.
Rank all later papers; score AUC and how many targets land in the top 1% of the feed."""
import sys,json; from bench import *; e,f=sys.argv[1:3]; D=e.rsplit('/',1)[0]; X=np.load(e).astype('f4'); d=json.load(open(f'{D}/{f}.json')); d=d.get('papers',d); P=[d[i] for i in json.load(open(f'{D}/{f}_ids.json'))]; N=len(X); h=int(N*.6)
A={}
for i,p in enumerate(P):
    for a in p['authors']: A.setdefault(a,[]).append(i)
U=[([i for i in v if i<h],[i for i in v if i>=h]) for a,v in A.items() if len(a)>9 and 3<=sum(i<h for i in v)<=12 and 1<=sum(i>=h for i in v)<=12]; r=np.random.default_rng(0); U=[U[i] for i in r.permutation(len(U))[:1500]]
m=Budget(X,K=150,init=np.arange(N//4))
for i in range(N//4,N):
    m.ins(i)
    if i%2000==1999: m.tidy()
w=m.lab(N); cat=np.array([p['cat'] for p in P]); L=X[h:]; mu=X[:h].mean(0); res={}
for S,T in U:
    Z=L@X[S].T; c=nrm(X[S].sum(0)); sc={'random':r.random(N-h),'same arXiv category':np.isin(cat[h:],cat[S])+r.random(N-h)*.1,'same topic':np.isin(w[h:],w[S])+r.random(N-h)*.1,'mean of saved':L@c,'nearest saved':Z.max(1),'mean of 2 nearest':np.sort(Z,1)[:,-2:].mean(1),'nearest saved + same topic boost':Z.max(1)+.05*np.isin(w[h:],w[S])}
    t=np.array(T)-h
    for k,v in sc.items(): rk=np.array([(v>v[j]).mean() for j in t]); res.setdefault(k,[]).append((1-rk.mean(),(rk<.01).mean()))
print(e.rsplit('/',1)[1],'readers',len(U),'candidates',N-h)
for k,v in res.items(): v=np.array(v); print(f'  {k:34s} AUC {v[:,0].mean():.3f}  in top 1% {v[:,1].mean():.0%}')
