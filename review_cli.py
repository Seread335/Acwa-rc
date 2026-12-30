"""Research trial interface: real local MP4 -> learned ACWA memory -> event search / choice ranking.
No model download during inference, no data sent to external services.
"""
import argparse,pathlib,json,hashlib,torch,numpy as np,time
from ground_cli import find
def pool_native(s,x):
 T,H,W=[int(v) for v in x['video_grid_thw'][0].tolist()];H//=2;W//=2
 v=s['video'].float().numpy().reshape(T,H,W,-1);a=s['audio'].float().numpy();rows=[];loc=[]
 for i in range(T):
  for ri,ys in enumerate(np.array_split(np.arange(H),2)):
   for ci,xs in enumerate(np.array_split(np.arange(W),2)):
    if len(ys) and len(xs):rows.append(v[i][np.ix_(ys,xs)].mean(axis=(0,1)));loc.append([0,float(i*2+1),ri,ci])
 for i in range(0,len(a),50):rows.append(a[i:i+50].mean(0));loc.append([1,(i+len(a[i:i+50])/2)/25.,-1,-1])
 order=np.argsort(np.array(loc)[:,1],kind='stable')
 return np.stack(rows)[order],np.asarray(loc,np.float32)[order]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('command',choices=['ingest','search','list-events']);ap.add_argument('--video');ap.add_argument('--cache');ap.add_argument('--event');ap.add_argument('--root',default='.')
 args=ap.parse_args();root=pathlib.Path(args.root).resolve()
 if args.command=='list-events':
  print('\n'.join(np.load(root/'joint/ontology_pca.npz')['labels'].tolist()));return
 if not args.cache:ap.error('--cache required')
 cache=pathlib.Path(args.cache).resolve();cache.mkdir(parents=True,exist_ok=True)
 if args.command=='ingest':
  if not args.video:ap.error('--video required')
  from native_input import decode,process
  from native_memory import encode
  # ground_cli has configured threads; native load may set interop once, no change in model.
  from load_native import load
  from transformers import Qwen2_5OmniProcessor
  p=Qwen2_5OmniProcessor.from_pretrained('model',local_files_only=True);m=load();d=decode(pathlib.Path(args.video).resolve())
  st=time.perf_counter();x=process(p,d,'Analyze the recorded audiovisual observation.','combined');s,enc=encode(m,x);mem,loc=pool_native(s,x)
  np.savez_compressed(cache/'event-memory.npz',memory=mem,location=loc)
  meta=dict(source_sha256=d['source_sha256'],waveform_sha256=d['waveform_sha256'],duration=d['video_duration'],decode_frames=d['native_decoded_frames'],sampled_frames=d['actual_sample_count'],video_tokens=len(s['video']),audio_tokens=len(s['audio']),memory_tokens=len(mem),encoder_s=enc,memory_sha256=hashlib.sha256((cache/'event-memory.npz').read_bytes()).hexdigest())
  (cache/'manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
 else:
  if not args.event:ap.error('--event required')
  meta=json.load(open(cache/'manifest.json'));f=cache/'event-memory.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['memory_sha256']
  z=np.load(f);result=find(z['memory'],z['location'],meta['duration'],args.event,root)
  result['source_sha256']=meta['source_sha256'];print(json.dumps(result,indent=2))
if __name__=='__main__':main()
