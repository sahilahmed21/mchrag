import sys,json,time; from ox import *; W,n=sys.argv[1:3]; d=json.load(open(W+'/data/arxiv.json')); ks=json.load(open(W+'/data/ids.json')); m=Ox(f'{W}/m/{n}',n=='bge',th=10); t=time.time(); P=[]
for s in range(0,len(ks),500): P.append(m.enc([d[k]['title']+'\n'+d[k]['abs'] for k in ks[s:s+500]])); print(s,round((s+500)/(time.time()-t),1),flush=True)
np.save(f'{W}/data/{n}.npy',np.concatenate(P)); print('DONE',flush=True)
