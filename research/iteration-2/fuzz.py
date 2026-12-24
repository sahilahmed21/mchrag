import sys,time; from map2 import *; X=np.load(sys.argv[1]).astype('f4'); s=int(sys.argv[2]); r=np.random.default_rng(s); m=Map(X); live=set(); t=time.time(); b=0
for i in range(10000):
    grow=(i//2500)%2==0
    if not live or r.random()<(.8 if grow else .2):
        p=int(r.integers(len(X)))
        if p not in live: m.ins(p); live.add(p)
    else: p=int(r.choice(list(live))) if len(live)<50 else next(iter(live)); m.rem(p); live.discard(p)
    if i%250==0: m.check(live)
m.check(live); from collections import Counter; print('fuzz ok seed',s,'live',len(live),'topics',len(m.T),'areas',len(m.A),'min',min(map(len,m.T.values())),'area sizes',max(map(len,m.A.values())),Counter(e[0] for e in m.ev),f'{time.time()-t:.0f}s')
