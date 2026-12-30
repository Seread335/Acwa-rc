import json,pathlib,hashlib,subprocess,concurrent.futures
d=json.load(open('sources/omni.json'));assert d['sha']=='f75b40e3da2003cdd6e1829b1f420ca70797c34e'
tasks=[f for f in d['siblings'] if not f['rfilename'].startswith('.') and '/' not in f['rfilename'] and (f['rfilename'].endswith(('.json','.txt','.md')) or f['rfilename']=='LICENSE' or f['rfilename'] in ('model-00001-of-00003.safetensors','model-00002-of-00003.safetensors'))]
def fetch(f):
 n=f['rfilename'];p=pathlib.Path('model')/n
 u=f'https://huggingface.co/Qwen/Qwen2.5-Omni-3B/resolve/{d["sha"]}/{n}'
 if not p.exists() or p.stat().st_size!=f['size']:subprocess.run(['curl','-fsSL','--retry','2','--max-time','900','-o',str(p),u],check=True)
 assert p.stat().st_size==f['size']
 with p.open('rb') as z:h=hashlib.file_digest(z,'sha256').hexdigest()
 if 'lfs' in f:assert h==f['lfs']['sha256']
 else:
  b=p.read_bytes();assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==f['blobId']
 return dict(file=n,bytes=f['size'],sha256=h,revision=d['sha'])
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e:
 for x in e.map(fetch,tasks):print(json.dumps(x),flush=True)
