import json,pathlib,urllib.request,hashlib,zipfile,concurrent.futures,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];src=json.load(open(ROOT/'evidence/ARKitScenes-source.json'));vid=sys.argv[1] if len(sys.argv)>1 else '47333593';DEST=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else pathlib.Path('demo_raw')
rows=[r for r in src['rows'] if r['video_id']==vid and r['asset']!='highres_depth.zip']
assert len(rows)==4
def fetch(r):
 p=DEST/vid/r['asset'];p.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();n=0
 with urllib.request.urlopen(urllib.request.Request(r['url'],headers={'Cache-Control':'no-cache','Accept-Encoding':'identity'}),timeout=120) as q,p.open('wb') as f:
  assert q.status==200 and q.headers.get('ETag')==r['etag']
  while b:=q.read(1024*1024):h.update(b);n+=len(b);f.write(b)
 assert n==r['size'] and h.hexdigest()==r['sha256']==r['independent_get_sha256']
 if p.suffix=='.zip':
  with zipfile.ZipFile(p) as z:assert z.testzip() is None
 print(p,n,h.hexdigest(),flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(fetch,rows))
