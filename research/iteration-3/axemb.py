import sys,json,time; sys.path.insert(0,sys.argv[1]+'/exp'); from ox import *; import numpy as np
W,f,model=sys.argv[1:4]; d=json.load(open(f'{W}/d3/{f}.json')); d=d.get('papers',d); ks=sorted(d,key=lambda k:(d[k].get('date',''),k)); json.dump(ks,open(f'{W}/d3/{f}_ids.json','w')); T=[d[k]['title']+'\n'+d[k]['abs'] for k in ks]
if model=='potion':
    from model2vec import StaticModel; E=StaticModel.from_pretrained('minishlab/potion-base-8M').encode(T); E=E/np.linalg.norm(E,axis=1,keepdims=True)
else:
    m=Ox(f'{W}/m/{model}',model=='bge',th=9); t=time.time(); P=[]
    for s in range(0,len(T),500): P.append(m.enc(T[s:s+500])); print(f,model,s,round((s+500)/(time.time()-t),1),flush=True)
    E=np.concatenate(P)
np.save(f'{W}/d3/{f}_{model}.npy',E.astype('f4')); print('DONE',f,model,E.shape,flush=True)
