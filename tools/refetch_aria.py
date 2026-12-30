"""Fetch the official real sample, check hash against prior two independent GETs."""
import hashlib,json,pathlib,urllib.request,sys
root=pathlib.Path(__file__).resolve().parents[1];m=json.load(open(root/'evidence/aria-source-manifest.json'))['aria_gen2_sample_data_1.vrs'];dest=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'aria_gen2_sample_data_1.vrs')
dest.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();n=0
with urllib.request.urlopen(urllib.request.Request(m['url'],headers={'Cache-Control':'no-cache','Accept-Encoding':'identity'}),timeout=120) as r,dest.open('wb') as f:
 while b:=r.read(1024*1024):h.update(b);n+=len(b);f.write(b)
if n!=m['bytes'] or h.hexdigest()!=m['sha256']:raise ValueError('Publisher byte/hash mismatch')
print(dest,n,h.hexdigest())
