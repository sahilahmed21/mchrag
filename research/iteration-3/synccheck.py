import sqlite3,sys; W=sys.argv[1]; ref=None
for s in range(4):
    c=sqlite3.connect(f'{W}/d3/sync/s{s}.db'); q=lambda x:c.execute(x).fetchall()
    st=dict(q('select id,topic from paper')); vers=q('select sum(ver) from paper')[0][0]; ref=ref or st; replay={}
    for p,t,_ in q('select paper,topic,rev from placement order by rev'): replay[p]=t
    lastname=dict(q("select src,max(rev) from event where kind='rename' group by src")); names=dict(q('select id,name from topic where name is not null'))
    print('seed',s,'papers',len(st),'versions',vers,'unplaced',sum(t is None for t in st.values()),'same map as uninterrupted run:',st==ref,f"({sum(st[i]==ref[i] for i in ref)}/{len(ref)})",'| history replays to current map:',replay==st,'| rename events',len(q("select 1 from event where kind='rename'")),'last rename kept for every topic:',all(names.get(t)==f'n{r}' for t,r in lastname.items()),'| revisions',q('select count(*),max(id) from revision')[0],'placement rows',len(q('select 1 from placement')),'integrity',q('pragma integrity_check')[0][0])
