"""E1/E2 static: comparisons needed vs quality. usage: e1.py dataset tag variant"""
import sys,time,json; from common import *
n,tag,var=sys.argv[1:4]; X,Q,g=load(n,tag); N=len(X); Ex=topk(X,Q); fg,_=score(Ex,g,Ex); rng=np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 0); order=rng.permutation(N)
faiss.omp_set_num_threads(2); pts=[]; info={}
V={'paper':{},'paper_K1':{'K':1},'nogate':{'gate':False},'nogate_K1':{'gate':False,'K':1},'nogate_K1_B21':{'gate':False,'K':1,'Bmax':21},'adapt':{'adaptive':True},'nogate_adapt':{'gate':False,'adaptive':True}}
for e_ in ('.0','.3','.6','1.'): V['eps'+e_]={'eps':float(e_)}
for b_ in ('1','20'): V['bmin'+b_]={'Bmin':int(b_)}
t0=time.time()
if var in V:
    t=Tree(X,**V[var]).build(order); d=t.check(N); L=[len(u.ids) for u in t.leaves()]
    info=dict(leaves=len(L),depth=d,singletons=sum(l==1 for l in L),med=float(np.median(L)),protos=sum(len(u.P) for u in t.leaves())); b=time.time()-t0
    for W in (1,2,4,8,16,32,64):
        r,c=run(t,Q,W); pts.append((W,c/N,*score(r,g,Ex)))
elif var.startswith('ivf'):
    nl=int(var[3:]); v=IVF(X,order,nl); b=time.time()-t0; info=dict(leaves=nl)
    for p in (1,2,4,8,16,32,64,128):
        r,c=ivfrun(v,Q,p); pts.append((p,c/N,*score(r,g,Ex)))
elif var=='hnsw':
    h=faiss.IndexHNSWFlat(X.shape[1],16,faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction=100; h.add(X[order]); b=time.time()-t0; st=faiss.cvar.hnsw_stats
    for ef in (10,20,40,80,160,320):
        h.hnsw.efSearch=ef; st.reset(); I=h.search(Q,10)[1]; pts.append((ef,st.ndis/len(Q)/N,*score(order[I],g,Ex)))
def need(col,target):                      # % of corpus compared to reach a target (log-linear interpolation)
    p=sorted((x[1],x[col]) for x in pts)
    for (a,u),(c,v) in zip(p,p[1:]):
        if u>=target: return 100*a
        if v>=target: return 100*float(np.exp(np.log(a)+(np.log(c)-np.log(a))*(target-u)/(v-u)))
    return None
o=dict(ds=n,tag=tag,var=var,flat_gold5=round(fg,4),need_agree95=need(3,.95),need_gold99=need(2,.99*fg),build_s=round(b,1),**info,pts=[[round(float(y),4) for y in x] for x in pts])
json.dump(o,open(f'{D}res_e1_{tag}{n}_{var}_{sys.argv[4] if len(sys.argv)>4 else 0}.json','w'))
f=lambda v:'  n/a' if v is None else f'{v:5.1f}'
print(f"{n[:8]:8s} {var:14s} agree95@{f(o['need_agree95'])}%  gold99@{f(o['need_gold99'])}%  build {b:5.1f}s {info}")
