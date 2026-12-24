"""Two-year sample: per week, one midweek day, first 200 submissions; plus the true size of each weekly window (totalResults)."""
import sys,time,json,datetime as dt,urllib.request,urllib.parse,xml.etree.ElementTree as ET
D,cats,name,weeks,cap=sys.argv[1],sys.argv[2].split(','),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); A='{http://www.w3.org/2005/Atom}'; R='{http://arxiv.org/schemas/atom}'; O='{http://a9.com/-/spec/opensearch/1.1/}'; out={}; vol={}
q='('+' OR '.join('cat:'+c for c in cats)+')'; end=dt.date(2026,12,16)
def get(a,b,n):
    u='https://export.arxiv.org/api/query?'+urllib.parse.urlencode(dict(search_query=f'{q} AND submittedDate:[{a:%Y%m%d}0000 TO {b:%Y%m%d}0000]',start=0,max_results=n,sortBy='submittedDate',sortOrder='ascending'))
    for t in range(5):
        try:
            r=ET.fromstring(urllib.request.urlopen(u,timeout=60).read()); n_=int(r.find(O+'totalResults').text)
            if n_: time.sleep(3.2); return n_,r.findall(A+'entry')
        except Exception as e: print('retry',a,e,flush=True)
        time.sleep(5*(t+1))
    return 0,[]
for w in range(weeks-1,-1,-1):
    d=end-dt.timedelta(days=7*w); n,es=get(d,d+dt.timedelta(days=1),cap); vol[str(d)]=n
    for e in es: out[e.find(A+'id').text.rsplit('/',1)[1]]=dict(title=' '.join(e.find(A+'title').text.split()),abs=' '.join(e.find(A+'summary').text.split()),date=e.find(A+'published').text,cat=e.find(R+'primary_category').get('term'),cats=[c.get('term') for c in e.findall(A+'category')],authors=[a.find(A+'name').text for a in e.findall(A+'author')])
    if w%10==0: print(d,n,len(out),flush=True); json.dump(dict(papers=out,vol=vol),open(f'{D}/{name}.json','w'))
print('DONE',len(out),flush=True)
