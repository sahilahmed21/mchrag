"""Novelty: hide real named concepts, then ask whether distance scores rank their first papers above other new papers of the same week. Also what the top 'novel' papers look like."""
import sys,json,datetime as dt; from bench import *; from sklearn.metrics import roc_auc_score as auc
W=sys.argv[1]; D=W+'/d3'; X=np.load(D+'/six_bge.npy').astype('f4'); d=json.load(open(D+'/six.json'))['papers']; ids=json.load(open(D+'/six_ids.json')); N=len(X); txt=[(d[i]['title']+' '+d[i]['abs']).lower() for i in ids]; res=[]
con=['vision-language-action','generative retrieval','spiking neural','emotion recognition','knowledge distillation','text-to-sql','federated learning','code review','protein','sentiment analysis','speech recognition','test-time training']
for c in con:
    has=np.array([c in t for t in txt]); h=N//2; past=np.where(~has[:h])[0]; new=np.arange(h,h+3000); y=has[new]
    if y.sum()<5: continue
    P=X[past]; I=faiss.IndexFlatIP(384); I.add(P); lab=km(P,150); C=nrm(np.stack([P[lab==t].sum(0) for t in range(150)])); Z=X[new]; a=[auc(y,-(Z@C.T).max(1)),auc(y,-I.search(Z,1)[0][:,0]),auc(y,-I.search(Z,10)[0][:,9])]; res.append(a); 
print('novelty AUC over',len(res),'hidden concepts: distance to topic %.2f, nearest paper %.2f, 10th nearest %.2f'%tuple(np.mean(res,0)))
P=X[:N-1000]; I=faiss.IndexFlatIP(384); I.add(P); s=I.search(X[-1000:],10)[0][:,9]; print('top "novel" recent papers:'); [print('    ',d[ids[N-1000+i]]['cat'],d[ids[N-1000+i]]['title'][:95]) for i in np.argsort(s)[:8]]
