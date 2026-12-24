import sqlite3,json,sys,time,os,numpy as np,re
W=sys.argv[1]; d=json.load(open(W+'/data/arxiv.json')); ks=json.load(open(W+'/data/ids.json')); r=np.random.default_rng(0)
SW=set('a an the of and or in on for to with by from at as is are via using based towards toward how what when do does can it its their large language model models learning'.split())
print('sqlite',sqlite3.sqlite_version)
for mult in (10,):
    p=f'{W}/data/size2.db'; [os.remove(p+x) for x in ('','-wal','-shm') if os.path.exists(p+x)]; db=sqlite3.connect(p); db.execute('pragma journal_mode=wal'); N=len(ks)*mult
    db.executescript("create table paper(id integer primary key,title,abstract,embedding blob,topic_id); create virtual table paper_fts using fts5(title,abstract,content='paper',content_rowid='id',tokenize='porter unicode61');")
    X=r.normal(size=(N,384)).astype('f4'); t=time.time()
    with db: db.executemany('insert into paper values(?,?,?,?,?)',((i,d[ks[i%len(ks)]]['title'],d[ks[i%len(ks)]]['abs'],X[i].tobytes(),i%(N//45)) for i in range(N))); db.execute("insert into paper_fts(paper_fts) values('rebuild')")
    w=time.time()-t; db.execute('pragma wal_checkpoint(truncate)'); t=time.time(); M=np.frombuffer(b''.join(x[0] for x in db.execute('select embedding from paper order by id')),'f4').reshape(N,384); l=time.time()-t
    v=[];f=[]
    for i in range(30):
        q=X[i]; t=time.time(); s=M@q; o=np.argpartition(-s,50)[:50]; v.append(time.time()-t); t=time.time(); m=' OR '.join(f'"{x}"' for x in [x for x in re.findall(r'\w+',d[ks[i*7]]['title'].lower()) if x not in SW]); db.execute('select rowid from paper_fts where paper_fts match ? order by bm25(paper_fts) limit 50',(m,)).fetchall(); f.append(time.time()-t)
    t=time.time()
    with db: db.executemany('update paper set topic_id=? where id=?',((1,i) for i in range(2000)))
    print(f'{N} papers: db {os.path.getsize(p)/1e6:.0f} MB, load {1e3*l:.0f} ms, vector scan p95 {1e3*np.quantile(v,.95):.1f} ms, keyword p95 {1e3*np.quantile(f,.95):.1f} ms, commit 2000 moves {1e3*(time.time()-t):.0f} ms, bulk load {w:.1f}s')
os.remove(p)
