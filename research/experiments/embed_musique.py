# Embed title+text with BGE-m3 dense head (CLS, L2-normalised). Resumable shards.
import json,sys,time,os,numpy as np
from sentence_transformers import SentenceTransformer
D=sys.argv[1]; import torch; torch.set_num_threads(6); m=SentenceTransformer('BAAI/bge-small-en-v1.5',device='cpu'); m.max_seq_length=400
for n in sys.argv[2:]:
    c=json.load(open(f'{D}/{n}_corpus.json')); q=json.load(open(f'{D}/{n}.json'))
    for kind,t in (('q',['Represent this sentence for searching relevant passages: '+x['question'] for x in q]),('c',[x['title']+'\n'+x['text'] for x in c])):
        out=f'{D}/small_{n}_{kind}.npy'
        if os.path.exists(out): continue
        parts=[]
        for s in range(0,len(t),512):
            p=f'{D}/shard_small_{n}_{kind}_{s}.npy'
            if not os.path.exists(p):
                t0=time.time(); e=m.encode(t[s:s+512],batch_size=64,normalize_embeddings=True); np.save(p,e.astype('f4'))
                print(n,kind,s,len(e),f'{len(e)/(time.time()-t0):.1f}/s',flush=True)
            parts.append(np.load(p))
        np.save(out,np.concatenate(parts)); print('DONE',out,flush=True)
