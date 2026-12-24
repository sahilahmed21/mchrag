import sys,json,time,numpy as np
D,kind=sys.argv[1:3]; d=json.load(open(D+'/arxiv.json')); ks=sorted(d,key=lambda k:d[k]['date']); T=[d[k]['title']+'\n'+d[k]['abs'] for k in ks]; json.dump(ks,open(D+'/ids.json','w'))
if kind=='potion':
    from model2vec import StaticModel; m=StaticModel.from_pretrained('minishlab/potion-base-8M'); t=time.time(); E=m.encode(T)
else:
    import torch; torch.set_num_threads(8); from sentence_transformers import SentenceTransformer
    m=SentenceTransformer({'bge':'BAAI/bge-small-en-v1.5','mini':'sentence-transformers/all-MiniLM-L6-v2'}[kind],device='cpu'); m.max_seq_length=256; t=time.time(); P=[]
    for s in range(0,len(T),512): P.append(m.encode(T[s:s+512],batch_size=32)); print(kind,s,round((s+len(P[-1]))/(time.time()-t),1),'/s',flush=True)
    E=np.concatenate(P)
E=E/np.linalg.norm(E,axis=1,keepdims=True); np.save(f'{D}/{kind}.npy',E.astype('f4')); print('DONE',kind,E.shape,round(len(T)/(time.time()-t),1),'/s',flush=True)
