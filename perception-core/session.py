"""Join verified Direct-AV timelines to one typed perception memory without re-encoding.

All stored scores are relative evidence, never claims of event presence.
A complete session directory contains the cached Direct-AV timelines and typed memory.
Original media is checked on admission; later inspection can work after media is detached.
"""
import argparse,json,pathlib,sys,time,math
import numpy as np
P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'direct-av'))
sys.path.insert(0,str(P.parent/'direct-av'/'native'))
from acwa_native.index import NativeEvidenceIndex
from evidence_memory import EvidenceMemory,digest,sha,write

def __getattr__(name):
 if name in ('verify_index','visual_readout'):
  import fast_search
  return getattr(fast_search,name)
 if name in ('load','ingest_timeline','qembed','ranks'):
  import fast_av_timeline
  return getattr(fast_av_timeline,'ingest' if name=='ingest_timeline' else name)
 raise AttributeError(name)

def rel(root,path):
 path=pathlib.Path(path).resolve()
 return str(path.relative_to(root.resolve()))

def cached(root,entry,admit=False):
 p=root/entry['path'];r=json.load(open(p/'timeline.json'))
 assert digest(p/'timeline.json')==entry['timeline_sha'] and r['source_sha256']==entry['source_sha']
 source=list(p.glob('original.*'))
 if source:assert len(source)==1 and digest(source[0])==entry['source_sha']
 elif admit:raise ValueError('original source is required for admission')
 z=np.load(p/'source_meta.npz',allow_pickle=False)
 assert digest(p/'source_meta.npz')==entry['meta_sha'] and sha(z['decoded_pcm'])==r['pcm_hash']
 ix=NativeEvidenceIndex(p/'evidence');bundles=[]
 for w in r['windows']:
  b={}
  for mod,s in w['streams'].items():
   ar,meta=ix.exact_bundle(s['keys'][0])
   assert {k:sha(v) for k,v in ar.items()}==s['hashes']
   assert meta['source_sha256']==r['source_sha256'] and meta['span_s']==w['span_s']
   if mod=='audio':assert np.array_equal(ar['native_embedding'][0],np.array(w['audio_embedding'],np.float32))
   else:assert np.array_equal(ar['logits_per_video'][0],np.array(w['visual_score'],np.float32))
   b[mod]=ar
  bundles.append(b)
 return r,bundles,bool(source)

def build(root,paths):
 from fast_search import verify_index
 root=pathlib.Path(root);records={};arrays={};sources=[];t=time.perf_counter()
 if (root/'session.json').exists():raise FileExistsError('immutable session already exists')
 for path in paths:
  p=pathlib.Path(path);r,bundles=verify_index(p);sh=r['source_sha256']
  if any(z['source_sha']==sh for z in sources):raise ValueError('duplicate source')
  e=dict(path=rel(root,p),source_sha=sh,timeline_sha=digest(p/'timeline.json'),meta_sha=digest(p/'source_meta.npz'),windows=len(bundles))
  for i,(w,b) in enumerate(zip(r['windows'],bundles)):
   span=[round(x*1e6) for x in w['span_s']]
   for mod,array in [('video',b['video']['mit_pool'][0]),('audio',b['audio']['native_embedding'][0])]:
    key=f'{sh}_{i:06d}_{mod}';assert array.dtype==np.float32
    records[key]=dict(modality=mod,status='observed',source_sha=sh,interval_us=span,available_after_us=math.ceil(w['span_s'][1]*1e6) if w['span_s'][1]-w['span_s'][0]<2 else span[1],native_stream=w['streams'][mod]['keys'][0],cache_path=e['path'],encoder='XCLIP a2e27a78a2b5d802e894b8a1ef14f3a8ce490963' if mod=='video' else 'CLAP2-XXS 2557ac6ae340055f69cf6c2213899a123817d776')
    arrays[key]=array.copy()
  sources.append(e)
 EvidenceMemory.create(root/'memory',records,arrays)
 write(root/'session.json',dict(schema='acwa/av-session/1',sources=sources,records=len(records),memory_manifest_sha=digest(root/'memory/manifest.json'),admission='Original and all cached native arrays were integrity checked at build; later offline reads verify cache, not absent original.'))
 result=inspect(root);result['build_s']=time.perf_counter()-t;return result

def open_session(root):
 root=pathlib.Path(root);s=json.load(open(root/'session.json'));assert s['schema']=='acwa/av-session/1' and digest(root/'memory/manifest.json')==s['memory_manifest_sha'];return s,EvidenceMemory(root/'memory')

def inspect(root):
 root=pathlib.Path(root);s,mem=open_session(root);t=time.perf_counter();n=0;present=[]
 for e in s['sources']:
  r,bs,source=cached(root,e);present.append(source);assert len(bs)==e['windows']
  for i,(w,b) in enumerate(zip(r['windows'],bs)):
   for mod,a in [('video',b['video']['mit_pool'][0]),('audio',b['audio']['native_embedding'][0])]:
    k=f'{e["source_sha"]}_{i:06d}_{mod}';m=mem.manifest['records'][k]
    assert m['source_sha']==e['source_sha'] and m['interval_us']==[round(x*1e6) for x in w['span_s']] and m['native_stream']==w['streams'][mod]['keys'][0] and np.array_equal(mem.get(k,mod),a)
    n+=1
 assert n==s['records']==len(mem.manifest['records'])
 return dict(PASS=True,records=n,sources=len(present),original_present=sum(present),memory_sha=mem.manifest['file_sha'],verify_s=time.perf_counter()-t)
def select(root,source_sha,at_us,as_of_us=None):
 root=pathlib.Path(root);_,m=open_session(root);out={}
 for mod in ['video','audio']:
  matches=[(k,r) for k,r in m.manifest['records'].items() if r['modality']==mod and r['source_sha']==source_sha and r['interval_us'][0]<=at_us<r['interval_us'][1]]
  if not matches:out[mod]={'status':'unknown','reason':'missing_observation'}
  else:
   assert len(matches)==1;k,r=matches[0]
   if as_of_us is not None and r['available_after_us']>as_of_us:out[mod]={'status':'unknown','reason':'not_yet_observed'}
   else:out[mod]=dict(status='observed',key=k,interval_us=r['interval_us'],sha=sha(m.get(k,mod)))
 return out
def search(root,queries,models,top=3):
 from fast_search import visual_readout
 from fast_av_timeline import qembed,ranks
 root=pathlib.Path(root);s,mem=open_session(root);m,p,a=models;results=[]
 for e in s['sources']:
  r,b,_=cached(root,e)
  for i,w in enumerate(b):
   assert np.array_equal(mem.get(f"{e['source_sha']}_{i:06d}_video",'video'),w['video']['mit_pool'][0])
   assert np.array_equal(mem.get(f"{e['source_sha']}_{i:06d}_audio",'audio'),w['audio']['native_embedding'][0])
  visual,tx=visual_readout(m,p,b,queries);aq=qembed(a,queries);audio=np.array([w['audio_embedding'] for w in r['windows']],np.float32)@aq.T
  for j,q in enumerate(queries):
   scores={k:x[:,j] for k,x in visual.items()};scores['audio']=audio[:,j]
   known=q in r['visual_queries']
   if known:scores['visual_conditioned_ingest']=np.array([w['visual_score'][r['visual_queries'].index(q)] for w in r['windows']])
   scores['frame_max_audio_rank_mean']=-(ranks(scores['frame_max'])+ranks(scores['audio']))/2
   rows={k:[dict(window=int(i),span_s=r['windows'][i]['span_s'],score=float(v[i]),event_presence='unknown') for i in np.argsort(-v,kind='stable')[:top]] for k,v in scores.items()}
   results.append(dict(source_sha=e['source_sha'],query=q,event_presence='unknown',conditioned_visual_available=known,results=rows))
 return results
def ingest(root,inputs,models,queries):
 from fast_av_timeline import ingest as ingest_timeline
 root=pathlib.Path(root);root.mkdir(exist_ok=False,parents=True);paths=[]
 for x in inputs:
  src=pathlib.Path(x);path=root/digest(src)
  ingest_timeline(src,path,models,queries);paths.append(path)
 return build(root,paths)
def main():
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
 b=s.add_parser('build');b.add_argument('root');b.add_argument('paths',nargs='+')
 i=s.add_parser('inspect');i.add_argument('root')
 t=s.add_parser('at');t.add_argument('root');t.add_argument('source_sha');t.add_argument('at_us',type=int);t.add_argument('--as-of-us',type=int)
 q=s.add_parser('prepare-readout');q.add_argument('root');q.add_argument('--xclip-dir',default=str(P/'models/xclip'));q.add_argument('--clap-dir',default=str(P/'models/xxs'))
 for cmd in ['ingest','search']:
  q=s.add_parser(cmd);q.add_argument('root')
  q.add_argument('inputs' if cmd=='ingest' else 'queries',nargs='+')
  q.add_argument('--xclip-dir',default=str(P/'models/xclip'));q.add_argument('--clap-dir',default=str(P/'models/xxs'))
  if cmd=='ingest':q.add_argument('--seed-queries',nargs='+',default=['a person interacting with objects','environmental sound'])
  else:q.add_argument('--top',type=int,default=3);q.add_argument('--readout-dir',help='Use a locally prepared text-side subset, without the full encoders')
 a=p.parse_args()
 if a.cmd=='build':r=build(a.root,a.paths)
 elif a.cmd=='inspect':r=inspect(a.root)
 elif a.cmd=='at':r=select(a.root,a.source_sha,a.at_us,a.as_of_us)
 elif a.cmd=='prepare-readout':
  from query_readout import extract
  root=pathlib.Path(a.root);root.mkdir(exist_ok=False,parents=True)
  r={'xclip':extract(a.xclip_dir,root/'xclip','xclip'),'clap':extract(a.clap_dir,root/'clap','clap')}
 else:
  if a.cmd=='search' and a.readout_dir:
   from query_readout import load as load_readout
   root=pathlib.Path(a.readout_dir);models,load_s=load_readout(root/'xclip',root/'clap')
  else:
   from fast_av_timeline import load
   models,load_s=load(a.xclip_dir,a.clap_dir)
  r=ingest(a.root,a.inputs,models,a.seed_queries) if a.cmd=='ingest' else {'queries':search(a.root,a.queries,models,a.top)}
  r['load_s']=load_s
 print(json.dumps(r,indent=2))
if __name__=='__main__':main()
