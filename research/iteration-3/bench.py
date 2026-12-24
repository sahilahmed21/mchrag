"""Streaming clustering benchmark. All methods: see papers in date order; labels scored at 50% and 100%.
Quality is reported relative to batch k-means with the SAME number of topics, because every raw score depends on that number.
usage: bench.py data.json emb.npy ids.json method[:params]"""
import sys,json,time,warnings; warnings.filterwarnings('ignore'); from map3 import *; import faiss; from scipy.optimize import linear_sum_assignment as lsa; from sklearn.metrics import adjusted_mutual_info_score as ami
faiss.omp_set_num_threads(1)
def km(X,k,seed=0): q=faiss.Kmeans(X.shape[1],k,niter=20,spherical=True,seed=seed,min_points_per_centroid=1); q.train(X); return (X@nrm(q.centroids).T).argmax(1)
def neigh(X,k=10): I=faiss.IndexFlatIP(X.shape[1]); I.add(X); return I.search(X,k+1)[1][:,1:]
def same(w,nn): ok=w>=0; return float((w[nn[ok]]==w[ok][:,None]).mean())
def author_pairs(P):
    a={}
    for i,p in enumerate(P):
        for n in set(p.get('authors',[])): a.setdefault(n,[]).append(i)
    r=[(x,y) for v in a.values() if 2<=len(v)<=8 for i,x in enumerate(v) for y in v[i+1:]]; return np.array(sorted(set(r))) if r else None
def pairs(w,A): ok=(w[A[:,0]]>=0)&(w[A[:,1]]>=0); return float((w[A[ok,0]]==w[A[ok,1]]).mean())
def kept(a,b):
    """share of papers keeping their topic from half-time to the end, after the best one-to-one matching of topics"""
    ok=(a>=0)&(b>=0); ua,ia=np.unique(a[ok],return_inverse=True); ub,ib=np.unique(b[ok],return_inverse=True); C=np.zeros((len(ua),len(ub))); np.add.at(C,(ia,ib),1); r,c=lsa(-C); return C[r,c].sum()/ok.sum()
def params(s): return {k:(None if v=='None' else v if not v.replace('.','').isdigit() else float(v) if '.' in v else int(v)) for k,v in (x.split('=') for x in s.split(',') if x)}
EV=[]
def run(X,spec,wk):
    N=len(X); h=N//2; name,_,ps=spec.partition(':'); p=params(ps); out={}
    if name=='map':
        td=p.pop('tidy',1); m=Map3(X,**p)
        for i in range(N):
            m.ins(i)
            if td and i%wk==wk-1: m.tidy()
            if i==h-1: out['a']=m.lab(N)
        m.check(range(N)); out['b']=m.lab(N); out['m']=m
    elif name=='budget':
        n0=N//4; m=Budget(X,init=np.arange(n0),**p); out['m']=m
        for i in range(n0,N):
            m.ins(i)
            if i%wk==wk-1: m.tidy()
            if i==h-1: out['a']=m.lab(N); e0=len(m.ev)
        m.check(range(N)); out['b']=m.lab(N); EV[:]=[len(m.ev)-e0]
    elif name=='online':                                  # sequential k-means: k fixed from the first half, each paper nudges its centroid
        k=p['k']; w=np.empty(N,int); w[:h]=km(X[:h],k); S=np.stack([X[:h][w[:h]==j].sum(0) for j in range(k)]); C=nrm(S); out['a']=np.r_[w[:h],-np.ones(N-h,int)]
        for i in range(h,N): j=int((C@X[i]).argmax()); S[j]+=X[i]; C[j]=nrm(S[j]); w[i]=j
        out['b']=(X@C.T).argmax(1)
    elif name=='birch':
        from sklearn.cluster import Birch; b=Birch(threshold=p['t'],branching_factor=50,n_clusters=None)
        for a in range(0,N,wk):
            b.partial_fit(X[a:a+wk])
            if a<h<=a+wk: out['a']=np.r_[b.predict(X[:h]),-np.ones(N-h,int)]
        out['b']=b.predict(X)
    elif name=='kmeans': out['a']=np.r_[km(X[:h],p['k']//2 if p.get('grow') else p['k']),-np.ones(N-h,int)]; out['b']=km(X,p['k'])
    elif name=='bertopic':                                # default pipeline (UMAP + HDBSCAN), refit at each checkpoint
        from bertopic import BERTopic; from umap import UMAP; from hdbscan import HDBSCAN; from sklearn.feature_extraction.text import CountVectorizer
        f=lambda Z,T: np.array(BERTopic(umap_model=UMAP(n_neighbors=15,n_components=5,min_dist=0,metric='cosine',random_state=0),hdbscan_model=HDBSCAN(min_cluster_size=p.get('mcs',10),metric='euclidean',cluster_selection_method='eom'),vectorizer_model=CountVectorizer(stop_words='english',min_df=1),embedding_model=None).fit_transform(T,Z)[0])
        out['a']=np.r_[f(X[:h],TXT[:h]),-np.ones(N-h,int)]; out['b']=f(X,TXT)
    return out
if __name__=='__main__':
    d=json.load(open(sys.argv[1])); d=d.get('papers',d); ids=json.load(open(sys.argv[3])); P=[d[i] for i in ids]; X=np.load(sys.argv[2]).astype('f4'); N=len(X); TXT=[p['title']+' '+p['abs'] for p in P]; spec=sys.argv[4]; wk=int(sys.argv[5]) if len(sys.argv)>5 else 540
    t=time.time(); o=run(X,spec,wk); dt=time.time()-t; w=o['b']; nn=neigh(X); u,c=np.unique(w[w>=0],return_counts=True); k=len(u); A=author_pairs(P); ref=km(X,k); cat=np.array([p['cat'] for p in P]); ok=w>=0
    r=dict(method=spec,emb=sys.argv[2].rsplit('/',1)[1][:-4],n=N,topics=k,size_med=int(np.median(c)),size_max=int(c.max()),unassigned=round(float((~ok).mean()),3),nn=round(same(w,nn),3),nn_kmeans_same_k=round(same(ref,nn),3),cat_ami=round(ami(cat[ok],w[ok]),3),cat_ami_kmeans=round(ami(cat,ref),3),kept=round(float(kept(o['a'],w)),3),sec=round(dt,1))
    if A is not None: r.update(coauthor=round(pairs(w,A),3),coauthor_kmeans=round(pairs(ref,A),3),author_pairs=len(A))
    r['events_2nd_half']=EV[0] if EV else None; print(json.dumps(r),flush=True); np.save(f"{sys.argv[2][:-4]}_lab_{spec.replace(':','_').replace(',','_')}.npy",w)
