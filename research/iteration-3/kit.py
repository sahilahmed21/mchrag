"""Human evaluation kit: one self-contained HTML page. 30 budget-map topics + 30 k-means topics, shuffled and unlabelled; the outsider comes from a NEARBY topic (rank 4-12), so guessing by field is not enough."""
import sys,json,html; from bench import *; W,out=sys.argv[1:3]; D=W+'/d3'; X=np.load(D+'/six_bge.npy').astype('f4'); d=json.load(open(D+'/six.json'))['papers']; ids=json.load(open(D+'/six_ids.json')); r=np.random.default_rng(11); it=[]; N=len(X)
for n,w in (('map',np.load(D+'/six_bge_lab_budget_K=150.npy')),('kmeans',km(X,150))):
    u=[t for t in np.unique(w) if (w==t).sum()>=20]; C=nrm(np.stack([X[w==t].sum(0) for t in u])); S=C@C.T
    for a in r.choice(len(u),30,False):
        b=np.argsort(-S[a])[r.integers(4,13)]; m=r.choice(np.where(w==u[a])[0],5,False); o=r.choice(np.where(w==u[b])[0]); q=r.permutation(6); L=[*m,o]; it.append(dict(k=n,t=[d[ids[L[i]]]['title'] for i in q],o=int(np.where(q==5)[0][0])))
it=[it[i] for i in r.permutation(len(it))]; J=json.dumps(it).replace('<','\\u003c')
open(out,'w').write('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Topic check</title>
<style>body{font:17px/1.5 system-ui;max-width:46rem;margin:2rem auto;padding:0 1rem;color-scheme:light dark}button{display:block;width:100%;text-align:left;font:inherit;padding:.6rem .8rem;margin:.4rem 0;cursor:pointer}textarea{width:100%;height:9rem}</style>
<h1>Which paper does not belong?</h1><p>Five of the six papers were grouped together. One comes from a nearby group. Pick the outsider. There are 60 questions, about 15 minutes. You can close the page and continue later.</p>
<p id="p" aria-live="polite"></p><div id="q"></div>
<script>const Q='''+J+''';let A=JSON.parse(localStorage.topicCheck||"[]");const $=i=>document.getElementById(i);
function show(){const i=A.length,q=$("q");q.replaceChildren();if(i<Q.length){$("p").textContent="Question "+(i+1)+" of "+Q.length;[...Q[i].t,"I can't tell"].forEach((t,j)=>{const b=document.createElement("button");b.textContent=t;b.onclick=()=>{A.push(j);localStorage.topicCheck=JSON.stringify(A);show()};q.append(b)});return}
const s=k=>{const x=Q.map((e,i)=>[e,A[i]]).filter(([e])=>e.k==k);return x.filter(([e,a])=>a==e.o).length+" of "+x.length};$("p").textContent="Done. Our map: "+s("map")+". Standard k-means: "+s("kmeans")+". Guessing would score about 5 of 30.";const t=document.createElement("textarea");t.readOnly=true;t.setAttribute("aria-label","Your answers");t.value=JSON.stringify(A);q.append(t)}
show()</script></html>''')
print('items',len(it)); print(it[0])
