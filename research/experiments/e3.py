"""E3 growth: index 50%, insert in five 10% rounds, compare with rebuild at 100%. usage: e3.py dataset tag order(random|topic) variant"""
import sys,time,json; from common import *
n,tag,order,var=sys.argv[1:5]; X,Q,g=load(n,tag); N=len(X); rng=np.random.default_rng(0); o=rng.permutation(N)
if order=='topic':                                   # drift: whole topics arrive together; topics from k-means, first half never sees the later ones
    km=faiss.Kmeans(X.shape[1],40,niter=10,spherical=True,seed=1); km.train(X); a=(X@nrm(km.centroids).T).argmax(1); o=o[np.argsort(rng.permutation(40)[a[o]],kind='stable')]
faiss.omp_set_num_threads(2); Ex=topk(X,Q); fg,_=score(Ex,g,Ex); h=N//2; cuts=[h+round((N-h)*i/5) for i in range(6)]
KW={'paper':{},'nogate_K1':{'gate':False,'K':1},'nogate':{'gate':False},'nogate_K1_re':{'gate':False,'K':1,'reassign':True},'nogate_re':{'gate':False,'reassign':True}}
def curve(f):
    P=[]
    for w in (1,2,4,8,16,32,64):
        r,c=f(w); P.append((c/N,*score(r,g,Ex)))
    for (a,_,u),(c,_,v) in zip(P,P[1:]):
        if u>=.95: return 100*a
        if v>=.95: return 100*float(np.exp(np.log(a)+(np.log(c)-np.log(a))*(.95-u)/(v-u)))
    return float('nan')
if var in KW:
    t=Tree(X,**KW[var]).build(o[:h]); t.cost=0; ms=[]; cc=[]
    for a,b in zip(cuts,cuts[1:]):
        c0=t.cost; t0=time.time(); [t.insert(i) for i in o[a:b]]; ms.append(1e3*(time.time()-t0)/(b-a)); cc.append((t.cost-c0)/(b-a))
    t.check(N); inc=curve(lambda w:run(t,Q,w)); r=Tree(X,**KW[var]).build(o); reb=curve(lambda w:run(r,Q,w)); L=[len(u.ids) for u in t.leaves()]
    ex=dict(ms_first=ms[0],ms_last=ms[-1],cmp_first=cc[0],cmp_last=cc[-1],leaves=len(L),leaves_reb=len(r.leaves()),mx=max(L),moved=t.moved)
else:                                                # plain IVF: frozen centroids, append only
    nl=N//48; v=IVF(X,o[:h],nl//2 if var=='ivf_half' else nl); [v.add(o[a:b]) for a,b in zip(cuts,cuts[1:])]; inc=curve(lambda w:ivfrun(v,Q,w)); r=IVF(X,o,nl); reb=curve(lambda w:ivfrun(r,Q,w)); ex=dict(mx=max(map(len,v.L)),mx_reb=max(map(len,r.L)))
json.dump(dict(ds=n,order=order,var=var,inc=inc,reb=reb,**ex),open(f'{D}res_e3_{tag}{n}_{order}_{var}.json','w'))
print(f'{n[:8]:8s} {order:6s} {var:13s} scan for 95% agreement: grown {inc:5.1f}%  rebuilt {reb:5.1f}%  ',{k:round(float(x),1) for k,x in ex.items()})
