"""D3: does size-based splitting invent topics? For each topic that would be split at 64, is the split real (Anderson-Darling on the split axis), and is there a null reference?"""
import sys; from map3 import *; X=np.load(sys.argv[1]).astype('f4'); N=len(X); m=Map3(X)
A=[];orig=m.split
def spy(t):
    M=X[sorted(m.T[t])]; a,P=two(M,m.mf); mu=nrm(M.sum(0)); sd=(M-mu).std(0); r=np.random.default_rng(t)
    Z=M-M.mean(0); G=nrm(M.mean(0)+(r.normal(size=(len(M),len(M)))@Z)/np.sqrt(len(M))).astype('f4'); a2,P2=two(G,m.mf)   # Gaussian null with the same covariance: one blob, no sub-topics
    A.append((bimodal(M,P),bimodal(G,P2),float(P[0]@P[1]),float(P2[0]@P2[1]))); orig(t)
m.split=spy
for p in range(N):
    m.ins(p)
    if p%540==539: m.tidy()
A=np.array(A); crit=np.quantile(A[:,1],.95); print(sys.argv[1].rsplit('/',1)[1],'splits',len(A),'AD real median %.2f null median %.2f null p95 %.2f | splits better than 95%% of null: %.0f%% | centroid cosine real %.3f null %.3f'%(np.median(A[:,0]),np.median(A[:,1]),crit,100*(A[:,0]>crit).mean(),np.median(A[:,2]),np.median(A[:,3])))
