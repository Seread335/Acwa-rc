"""Model-neutral typed evidence; NumPy only, no host model initialization."""
import pathlib,json,hashlib
import numpy as np
WEIGHTS={'video':'026b7c13c9179bd7c48462d2b8b36ad1b162742854fc1f59c04c377c8a246b47','audio':'61e29803b0f463e84ddc9ed627f60cc88ed78eaf8ffeddc97f9e3ece81e7de01','spatial':'d6d91bfb18a1180b0b6f4e93b2305e22b7281dfdfdb03c7641473b518f0fcbb1'}
SHAPES={'video':(512,), 'audio':(224,), 'spatial':(2,8)}
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2))
class EvidenceMemory:
 """Exact typed tensor storage. Metadata has provenance, never target answers."""
 def __init__(self,path):
  self.path=pathlib.Path(path);self.manifest=json.load(open(self.path/'manifest.json'));self.z=np.load(self.path/'native.npz',allow_pickle=False)
  if digest(self.path/'native.npz')!=self.manifest['file_sha']:raise ValueError('memory file integrity')
  if set(self.z.files)!={k for k,v in self.manifest['records'].items() if v['status']=='observed'}:raise ValueError('memory index mismatch')
 @classmethod
 def create(cls,path,records,arrays):
  path=pathlib.Path(path);path.mkdir(exist_ok=False,parents=True)
  for k,meta in records.items():
   if meta['status']=='observed':
    a=arrays[k]
    if a.dtype!=np.float32 or a.shape!=SHAPES[meta['modality']] or not np.isfinite(a).all():raise ValueError('feature contract')
    meta.update(dtype=a.dtype.str,shape=list(a.shape),feature_sha=sha(a))
   elif k in arrays:raise ValueError('missing evidence cannot have tensor')
  np.savez(path/'native.npz',**arrays);write(path/'manifest.json',dict(schema='acwa/typed-evidence/1',file_sha=digest(path/'native.npz'),records=records))
  return cls(path)
 def get(self,key,kind):
  meta=self.manifest['records'].get(key)
  if meta is None:return None
  if meta['modality']!=kind:raise TypeError('evidence modality mismatch')
  if meta['status']!='observed':return None
  a=self.z[key]
  if a.dtype.str!=meta['dtype'] or list(a.shape)!=meta['shape'] or sha(a)!=meta['feature_sha']:raise ValueError('record integrity')
  return a.copy()
