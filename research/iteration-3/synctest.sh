cd ${WORK:?set WORK to a folder holding v3/ d3/ exp/ m/}/v3; export OMP_NUM_THREADS=1; s=$1; f=$WORK/d3/sync/s$s.db; rm -f $f*; n=0
if [ $s = 0 ]; then ${PY:-python} sync.py $f 0; else
( while [ ! -f $f.done ]; do ${PY:-python} -c "
import sqlite3,random,time
c=sqlite3.connect('$f',timeout=30,isolation_level=None)
for _ in range(20):
    time.sleep(.1)
    try:
        r=c.execute('select id from topic where gone is null order by random() limit 1').fetchone()
        if r: c.execute('begin immediate'); v=c.execute(\"insert into revision(kind) values('rename')\").lastrowid; c.execute('update topic set name=? where id=?',('n%d'%v,r[0])); c.execute(\"insert into event values(?,'rename',?,null,null)\",(v,r[0])); c.execute('commit')
    except sqlite3.Error as e: 
        if c.in_transaction: c.execute('rollback')
" ; done ) & 
until ${PY:-python} sync.py $f $((s*1000+n)) | grep -q finished; do n=$((n+1)); [ $n -gt 150 ] && break; done; touch $f.done; wait; fi
echo "seed $s crashes $n"
