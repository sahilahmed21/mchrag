"""Blind outsider test + keyword labels. Writes key to a separate file."""
import sys,json,numpy as np,re; from sklearn.feature_extraction.text import CountVectorizer
W,f=sys.argv[1:3]; d=json.load(open(W+'/data/arxiv.json')); ks=json.load(open(W+'/data/ids.json')); g=json.load(open(f'{W}/data/{f}')); r=np.random.default_rng(7); it=[]
for k,n in (('G','map'),('K','kmeans')):
    gs=[x for x in g[k] if len(x)>=10]
    for j in r.choice(len(gs),20,False):
        o=int(r.choice([i for i in range(len(gs)) if i!=j])); it.append((n,[int(x) for x in r.choice(gs[j],5,False)],int(r.choice(gs[o]))))
key=[]
for q,i in enumerate(r.permutation(len(it)),1):
    n,m,o=it[i]; L=m+[o]; p=r.permutation(6); key.append((q,n,'abcdef'[list(p).index(5)])); print(f'#{q} '+' | '.join('abcdef'[a]+') '+d[ks[L[b]]]['title'][:80] for a,b in enumerate(p)))
json.dump(key,open(W+'/data/key.json','w'))
docs=[' '.join(d[ks[i]]['title']+' '+d[ks[i]]['abs'] for i in x) for x in g['G']]; cv=CountVectorizer(ngram_range=(1,2),stop_words='english',min_df=2,max_df=.4,token_pattern=r'[a-zA-Z][a-zA-Z\-]{2,}'); M=cv.fit_transform(docs).toarray().astype('f4'); tf=M/M.sum(1,keepdims=True); z=tf*np.log(1+M.sum(1).mean()/M.sum(0)); v=cv.get_feature_names_out()
json.dump([[v[t] for t in np.argsort(-z[i])[:5]] for i in range(len(docs))],open(W+'/data/labels.json','w'))
