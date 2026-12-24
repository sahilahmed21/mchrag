"""Build the two subsets the experiments use: fiqa12 (all gold + random, 12k) and musique5 (first 5,120 passages, fully covered questions)."""
import glob, json
from common import *
X,Q,g=load('fiqa',''); rng=np.random.default_rng(0); G=sorted(set().union(*g)); rest=np.setdiff1d(np.arange(len(X)),G)
keep=np.sort(np.concatenate([G,rng.choice(rest,12000-len(G),False)])); m={int(o):i for i,o in enumerate(keep)}
np.savez(D+'fiqa12.npz',X=X[keep],Q=Q,G=np.array([','.join(str(m[i]) for i in s) for s in g]))
fs=sorted(glob.glob(D+'shard_small_musique_c_*.npy'),key=lambda f:int(f.split('_')[-1][:-4]))[:10]; X=np.concatenate([np.load(f) for f in fs]); Q=np.load(D+'small_musique_q.npy')
c=json.load(open(D+'musique_corpus.json')); q=json.load(open(D+'musique.json')); ix={(x['title'],x['text']):i for i,x in enumerate(c)}
g=[{ix[(p['title'],p.get('paragraph_text',p.get('text')))] for p in x['paragraphs'] if p['is_supporting']} for x in q]; k=[i for i,s in enumerate(g) if max(s)<len(X)]
np.savez(D+'musique5.npz',X=nrm(X),Q=nrm(Q[k]),G=np.array([','.join(map(str,g[i])) for i in k])); print('fiqa12',len(keep),'musique5',len(X),'questions',len(k))
