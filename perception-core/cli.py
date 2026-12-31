"""Local ACWA typed native evidence CLI; no external inference service."""
from raw import *
import argparse
def inspect(cache):
 cache=pathlib.Path(cache);m=EvidenceMemory(cache/'memory');proof=json.load(open(cache/'native-proof.json'));counts=0
 for key,r in proof.items():
  p=cache/'native'/r['file'];assert digest(p)==r['sha'];d=np.load(p,allow_pickle=False)
  assert set(d.files)==set(r['arrays'])
  for k,meta in r['arrays'].items():assert sha(d[k])==meta['sha'] and list(d[k].shape)==meta['shape'] and d[k].dtype.str==meta['dtype']
  kind=m.manifest['records'][key]['modality'];pool=d['mit_pool'][0] if kind=='video' else d['normalized_pool'][0];assert np.array_equal(pool,m.get(key,kind));counts+=sum(x['bytes'] for x in r['arrays'].values())
 return m,dict(PASS=True,records=len(proof),native_bytes=counts,keys=list(proof),memory_sha=m.manifest['file_sha'])
def ingest(a):
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);cache=pathlib.Path(a.cache);cache.mkdir(exist_ok=False);(cache/'native').mkdir();path=pathlib.Path(a.input);source_sha=digest(path);t=time.perf_counter()
 if a.kind=='video':
  m=VideoEncoder(P/'models/xclip')
  if a.end is None:
   with av.open(str(path)) as c:pts=np.array([float(f.pts*f.time_base) for f in c.decode(video=0)],np.float64)
   if len(pts)<8:raise ValueError('need eight actual frames')
   end=float(pts[-1]-pts[0])
  else:end=a.end
  if a.start<0 or end<=a.start:raise ValueError('invalid video interval')
  d,pool,timing=m.features(path,a.start,end);interval=[round(a.start*1e6),round(end*1e6)];encoder='XCLIP a2e27a78a2b5d802e894b8a1ef14f3a8ce490963'
 else:
  m=WaveformEncoder(P/'models/xxs');d,pool,timing=m.features(path);interval=[0,round(len(d['pcm'])/int(d['sample_rate'])*1e6)];encoder='CLAP2-XXS 2557ac6ae340055f69cf6c2213899a123817d776'
 key=a.kind+'_0';native_file=cache/'native'/(key+'.npz');np.savez(native_file,**d);proof={key:dict(file=native_file.name,sha=digest(native_file),arrays={k:dict(sha=sha(x),shape=list(x.shape),dtype=x.dtype.str,bytes=x.nbytes) for k,x in d.items()})};write(cache/'native-proof.json',proof)
 EvidenceMemory.create(cache/'memory',{key:dict(modality=a.kind,status='observed',source_sha=source_sha,interval_us=interval,encoder=encoder,native_file=native_file.name,native_file_sha=digest(native_file))},{key:pool.copy()});_,r=inspect(cache);r.update(seconds=time.perf_counter()-t,encoder_parameters=m.params,timing=timing);return r
def main():
 p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='cmd',required=True);i=sp.add_parser('ingest');i.add_argument('kind',choices=['video','audio']);i.add_argument('input');i.add_argument('cache');i.add_argument('--start',type=float,default=0.);i.add_argument('--end',type=float);i.add_argument('--threads',type=int,default=5)
 q=sp.add_parser('inspect');q.add_argument('cache')
 q=sp.add_parser('ask');q.add_argument('kind',choices=['video','audio']);q.add_argument('cache');q.add_argument('--prompt');q.add_argument('--weights',required=True,help='Directory containing locally available matching trained bridge checkpoints: video.safetensors, audio.safetensors, spatial.safetensors. These are not distributed.')
 a=p.parse_args()
 if a.cmd=='ingest':out=ingest(a)
 elif a.cmd=='inspect':_,out=inspect(a.cache)
 else:
  mem,_=inspect(a.cache);w=pathlib.Path(a.weights)
  r=Runtime(P/'text_model',{k:w/(k+'.safetensors') for k in WEIGHTS},mem);out=r.ask(a.kind,a.kind+'_0',a.prompt or ('Video action:' if a.kind=='video' else 'Audio event:'))
 print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
