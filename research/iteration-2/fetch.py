import sys,time,json,urllib.request,urllib.parse,xml.etree.ElementTree as ET
D=sys.argv[1]; A='{http://www.w3.org/2005/Atom}'; R='{http://arxiv.org/schemas/atom}'; out={}
q='cat:cs.IR OR cat:cs.DB OR cat:cs.DC OR cat:cs.CR'
for s in range(0,10000,1000):
    u='https://export.arxiv.org/api/query?'+urllib.parse.urlencode(dict(search_query=q,start=s,max_results=1000,sortBy='submittedDate',sortOrder='descending'))
    for t in range(4):
        try: b=urllib.request.urlopen(u,timeout=60).read(); es=ET.fromstring(b).findall(A+'entry')
        except Exception as e: print('retry',s,e,flush=True); es=[]
        if es: break
        time.sleep(6)
    for e in es: out[e.find(A+'id').text.rsplit('/',1)[1]]=dict(title=' '.join(e.find(A+'title').text.split()),abs=' '.join(e.find(A+'summary').text.split()),date=e.find(A+'published').text,cat=e.find(R+'primary_category').get('term'))
    print(s,len(es),len(out),flush=True); json.dump(out,open(D+'/arxiv.json','w')); time.sleep(3.5)
