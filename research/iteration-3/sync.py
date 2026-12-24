"""Throwaway model of the sync protocol: fetch pages -> embed NULLs -> place in batches, each batch one transaction with its history rows.
usage: sync.py db seed_for_crash(0=never)"""
import sys,sqlite3,os,json,random,signal; from map3 import *
db,seed=sys.argv[1],int(sys.argv[2]); W=os.path.dirname(os.path.abspath(__file__))+'/..'; R=random.Random(seed)
def tick(p=.004):
    if seed and R.random()<p: os.kill(os.getpid(),signal.SIGKILL)
X=np.load(W+'/d3/d8_potion.npy')[:3000].astype('f4'); revised={i:X[(i*7+11)%3000] for i in range(0,3000,97)}       # source: 3,000 papers in 6 days; some are revised on a later day
c=sqlite3.connect(db,isolation_level=None,timeout=30); c.execute('pragma journal_mode=wal'); c.executescript("""create table if not exists meta(k primary key,v);
create table if not exists revision(id integer primary key autoincrement,kind);
create table if not exists paper(id integer primary key,ver,emb blob,topic);
create table if not exists topic(id integer primary key,name,gone);
create table if not exists placement(paper,topic,rev,primary key(paper,rev)) without rowid;
create table if not exists event(rev,kind,src,dst,n);""")
def tx(f):
    c.execute('begin immediate'); 
    try: f(); tick(.02); c.execute('commit'); tick(.02)
    except BaseException: c.execute('rollback'); raise
get=lambda k,d: (c.execute('select v from meta where k=?',(k,)).fetchone() or (d,))[0]; put=lambda k,v: c.execute('insert into meta values(?,?) on conflict(k) do update set v=excluded.v',(k,v))
def fetch(day):
    recs=[(i,1) for i in range(day*500,day*500+500)]+[(i,2) for i in revised if i//500==day-2]                       # revised two days after first seen
    for a in range(0,len(recs),100):
        def f():
            for i,v in recs[a:a+100]: c.execute('insert into paper(id,ver) values(?,?) on conflict(id) do update set ver=excluded.ver,emb=null where excluded.ver>ver',(i,v)); tick(.0005)
        tx(f)
    tx(lambda:put('cursor',day+1))
def embed():
    while r:=c.execute('select id,ver from paper where emb is null order by id limit 64').fetchall():
        tx(lambda:[c.execute('update paper set emb=? where id=? and ver=?',((X[i] if v==1 else revised[i]).tobytes(),i,v)) for i,v in r])
def place():
    B=200
    while True:
        rows=c.execute('select id,emb,topic,ver from paper where emb is not null order by id').fetchall(); done={p:v for p,v in c.execute("select k,v from meta where k like 'pv%'")}
        E=np.zeros((3000,X.shape[1]),'f4')
        for i,e,_,_ in rows: E[i]=np.frombuffer(e,'f4')
        cur={i:t for i,_,t,_ in rows if t is not None}; todo=[i for i,_,t,v in rows if t is None or (v==2 and f'pv{i}' not in done)][:B]
        if not todo: return
        if not cur: m=Budget(E,K=60,init=np.array(todo)); 
        else:
            m=Budget(E,K=60); m.nx=c.execute('select max(id)+1 from topic').fetchone()[0]; z=np.zeros((m.nx+64,E.shape[1])); m.S=z; m.C=z.astype('f4').copy()
            for i in sorted(cur):
                if i not in todo: m.T.setdefault(cur[i],set()).add(i); m.of[i]=cur[i]
            for t in m.T: m._re(t)
            for i in todo: m.ins(i)
        m.tidy(); m.check(m.of)
        def f():
            rev=c.execute("insert into revision(kind) values('map')").lastrowid; old={t for t,in c.execute('select id from topic where gone is null')}
            for t in sorted(set(m.T)-old): c.execute('insert into topic(id) values(?)',(t,))
            for t in old-set(m.T): c.execute('update topic set gone=? where id=?',(rev,t))                                # never touches name
            for i in sorted(m.of):
                if cur.get(i)!=m.of[i]: c.execute('update paper set topic=? where id=?',(m.of[i],i)); c.execute('insert into placement values(?,?,?)',(i,m.of[i],rev)); tick(.0005)
            for _,k,a,b,n in m.ev: c.execute('insert into event values(?,?,?,?,?)',(rev,k,a,b,n))
            for i,_,_,v in rows:
                if i in todo and v==2: put(f'pv{i}',1)
        tx(f)
def settle():                                               # place only complete fetches; fetch again only when everything is placed
    if get('placed',0)<get('cursor',0): embed(); place(); tx(lambda:put('placed',get('cursor',0)))
def revise(d): tx(lambda:[c.execute('insert into paper(id,ver) values(?,2) on conflict(id) do update set ver=2,emb=null where ver<2',(i,)) for i in revised if i//500==d-2]); tx(lambda:put('cursor',d+1))
settle()
while (d:=get('cursor',0))<=7: (fetch if d<6 else revise)(d); settle()
print('finished')
