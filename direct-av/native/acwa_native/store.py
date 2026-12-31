"""Model-neutral lossless native sensor array storage, no torch dependency.
The encoder adapter sets raw representation/dtype, exact positional metadata,
source provenance; no quantization or pooling is performed here.
"""
import pathlib,json,hashlib,time,os
import numpy as np
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class NativeTokenStore:
 def __init__(self,root):self.root=pathlib.Path(root)
 def write(self,arrays,metadata):
  t=time.perf_counter();self.root.mkdir(parents=True,exist_ok=True);m=dict(schema='acwa-native-observation/0.1',metadata=metadata,arrays={})
  for name,a in arrays.items():
   if not name.replace('_','').isalnum():raise ValueError('unsafe array name')
   a=np.ascontiguousarray(a)
   if a.dtype.hasobject:raise ValueError('object arrays prohibited')
   p=self.root/(name+'.npy');tmp=self.root/(name+'.tmp.npy')
   np.save(tmp,a,allow_pickle=False);tmp.replace(p)
   m['arrays'][name]=dict(shape=list(a.shape),storage_dtype=a.dtype.str,bytes=p.stat().st_size,raw_data_bytes=a.nbytes,sha256=digest(p))
  f=self.root/'manifest.json';tmp=self.root/'manifest.tmp';tmp.write_text(json.dumps(m,indent=2));tmp.replace(f)
  return dict(seconds=time.perf_counter()-t,bytes=sum(x['bytes'] for x in m['arrays'].values())+f.stat().st_size,manifest_sha256=digest(f))
 def load(self,source_sha256,encoder_id,verify=True):
  t=time.perf_counter();m=json.load(open(self.root/'manifest.json'));assert m['schema']=='acwa-native-observation/0.1'
  if m['metadata']['source_sha256']!=source_sha256 or m['metadata']['encoder_id']!=encoder_id:raise ValueError('wrong recording or encoder')
  a={}
  for n,d in m['arrays'].items():
   if not n.replace('_','').isalnum():raise ValueError('unsafe array name')
   p=self.root/(n+'.npy')
   if p.resolve().parent!=self.root.resolve():raise ValueError('unsafe array path')
   if p.stat().st_size!=d['bytes'] or (verify and digest(p)!=d['sha256']):raise ValueError('native array corruption: '+n)
   v=np.load(p,mmap_mode='c',allow_pickle=False);assert list(v.shape)==d['shape'] and v.dtype.str==d['storage_dtype'];a[n]=v
  return a,m['metadata'],dict(seconds=time.perf_counter()-t,verified=verify)
 def select_interval(self,arrays,modality,start,end):
  # Native observations retained; selecting a subset for a query is not a mutation.
  # The encoder adapter supplies actual span estimates; return native row indices.
  if not np.isfinite([start,end]).all() or end<=start:raise ValueError('invalid interval')
  span=arrays[modality+'_time_span_s'];return np.flatnonzero((span[:,0]<end)&(span[:,1]>start))
