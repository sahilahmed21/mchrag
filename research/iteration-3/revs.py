"""v1 vs latest text of revised papers (sampled from the last 10k set, whose ids carry versions)."""
import sys,json,re,time,urllib.request,xml.etree.ElementTree as ET
D,src=sys.argv[1:3]; A='{http://www.w3.org/2005/Atom}'; ids=[i for i in json.load(open(src)) if int(re.search(r'v(\d+)$',i).group(1))>=2][:400]; out={}
for s in range(0,len(ids),100):
    r=ET.fromstring(urllib.request.urlopen('https://export.arxiv.org/api/query?max_results=100&id_list='+','.join(re.sub(r'v\d+$','v1',i) for i in ids[s:s+100]),timeout=60).read())
    for e in r.findall(A+'entry'): out[e.find(A+'id').text.rsplit('/',1)[1]]=dict(title=' '.join(e.find(A+'title').text.split()),abs=' '.join(e.find(A+'summary').text.split()))
    time.sleep(3.5)
json.dump(out,open(D+'/v1.json','w')); print('v1',len(out),'of',len(ids),flush=True)
