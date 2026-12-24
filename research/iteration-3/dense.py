"""Every paper in the six categories for the last 20 weeks."""
import sys,time,json,datetime as dt,urllib.request,urllib.parse,xml.etree.ElementTree as ET
D=sys.argv[1]; A='{http://www.w3.org/2005/Atom}'; R='{http://arxiv.org/schemas/atom}'; O='{http://a9.com/-/spec/opensearch/1.1/}'; out={}
q='('+' OR '.join('cat:'+c for c in 'cs.IR cs.AI cs.CL cs.DB cs.DC cs.SE'.split())+')'; a=dt.date(2026,7,29); end=dt.date(2026,12,16)
while a<end:
    b=a+dt.timedelta(days=7); s=0; tot=1; tries=0
    while s<tot and tries<8:
        u='https://export.arxiv.org/api/query?'+urllib.parse.urlencode(dict(search_query=f'{q} AND submittedDate:[{a:%Y%m%d}0000 TO {b:%Y%m%d}0000]',start=s,max_results=1000,sortBy='submittedDate',sortOrder='ascending')); time.sleep(3.3)
        try: r=ET.fromstring(urllib.request.urlopen(u,timeout=60).read()); es=r.findall(A+'entry'); tot=int(r.find(O+'totalResults').text)
        except Exception as e: print('retry',a,e,flush=True); es=[]
        if not es: tries+=1; time.sleep(5); continue
        for e in es: out[e.find(A+'id').text.rsplit('/',1)[1]]=dict(title=' '.join(e.find(A+'title').text.split()),abs=' '.join(e.find(A+'summary').text.split()),date=e.find(A+'published').text,cat=e.find(R+'primary_category').get('term'),authors=[x.find(A+'name').text for x in e.findall(A+'author')])
        s+=len(es)
    print(a,tot,len(out),flush=True); a=b; json.dump(out,open(D+'/dense.json','w'))
print('DONE',len(out),flush=True)
