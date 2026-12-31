"""Generic media input and native semantic retrieval. Experimental; not calibrated for arbitrary text."""
import pathlib,sys,json,hashlib,time,resource,shutil,tempfile, argparse, math
import numpy as np
P=pathlib.Path(__file__).parent
from model_adapter import load_media,media_crop,enc,sha,torch,AutoModel,AutoProcessor,NativeTokenStore,NativeEvidenceIndex,digest
MODEL_SHA='197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79'
REV='f9972ac22e696a105c482202646979e33e4b5a1e'
MODES=['audio','video','joint']
def load_model(mdir):
 assert digest(pathlib.Path(mdir)/'model.safetensors')==MODEL_SHA,'checkpoint not pinned'
 m=AutoModel.from_pretrained(mdir,torch_dtype=torch.float32,local_files_only=True).eval()
 return m,AutoProcessor.from_pretrained(mdir,local_files_only=True)
def ingest(path,out,model,proc,modes=MODES):
 path=pathlib.Path(path);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 src=digest(path);mdfile=out/'media.json';save=out/'source_meta.npz'
 if mdfile.exists():
  md=json.load(open(mdfile));assert md['source_sha256']==src and md['modes']==modes
 else:
  p,raw,tl,sr,origin=load_media(path)
  video_end=p[-1]+np.median(np.diff(p)) if len(p)>1 else p[-1]
  audio_end=tl[0,2]+len(raw)/sr;end=min(video_end,audio_end)
  count=int(math.floor(end/2))
  assert count>0 and p[0]<.1 and tl[0,2]<.1,'source lacks complete aligned windows'
  target=out/('original'+path.suffix.lower())
  shutil.copyfile(path,target);assert digest(target)==src
  np.savez(save,source_video_pts=p,decoded_pcm=raw,audio_frame_pts=tl,source_origin=np.array(origin),source_sr=np.array(sr))
  md={'source_sha256':src,'source_name':path.name,'source_native_frames':len(p),'source_native_samples_per_channel':len(raw),'source_sr':sr,'source_origin_s':origin,'video_end_estimate_s':float(video_end),'audio_end_s':float(audio_end),'complete_windows':count,'unencoded_tail_s':float(end-count*2),'modes':modes}
  mdfile.write_text(json.dumps(md,indent=2))
 sd=np.load(save,allow_pickle=False);p,raw,tl,sr=sd['source_video_pts'],sd['decoded_pcm'],sd['audio_frame_pts'],int(sd['source_sr'])
 idx=NativeEvidenceIndex(out/'evidence');windows=[];st=time.perf_counter()
 for i in range(md['complete_windows']):
  f=out/f'window_{i:04d}.json'
  if f.exists():windows.append(json.load(open(f)));continue
  lo,hi=2*i,2*i+2;t0=time.perf_counter()
  pix,ix,pcm,l,r=media_crop(path,p,raw,tl,sr,lo,hi)
  res={'window':[lo,hi],'frame_indices':ix.tolist(),'frame_pts':p[ix].tolist(),'pixel_sha':[sha(x) for x in pix],'pcm_range':[l,r],'modes':{},'source_sha256':src}; 
  for mode in modes:
   ar,e,stat=enc(model,proc,mode,pix,pcm);ar.update({'source_frame_indices':ix,'source_frame_pts':p[ix],'pixel_sha':np.array([sha(x) for x in pix]),'pcm_range':np.array([l,r]),'encoder_pcm16':pcm})
   meta={'source_sha256':src,'encoder_id':'google/embeddinggemma-2@'+REV,'mode':mode,'source_crop_s':[lo,hi],'frames':p[ix].tolist() if mode!='audio' else [],'audio_sample_bounds':[l,r] if mode!='video' else []}
   with tempfile.TemporaryDirectory(dir=out) as tmp:
    NativeTokenStore(tmp).write(ar,meta);keys=[]
    for k in ['native_embedding','last_hidden_state']:
     n=ar[k].shape[0] if k=='native_embedding' else int(np.prod(ar[k].shape[:2]))
     keys.append(idx.register(tmp,modality=mode,tensor_key=k,native_dtype=str(ar[k].dtype),spans=np.tile([lo,hi],(n,1)),available_after_s=hi,flatten_axes=1 if k=='native_embedding' else 2,time_mapping='whole 2-second observation, no causal claim before end',copy=True))
   res['modes'][mode]={'native_embedding':e[0].tolist(),'streams':keys,'stats':stat}
  res['wall_s']=time.perf_counter()-t0;res['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
  f.write_text(json.dumps(res,indent=2));windows.append(res);print(path.name,i+1,md['complete_windows'],round(res['wall_s'],2),flush=True)
 md['wall_s_this_run']=time.perf_counter()-st;md['model_parameters']=sum(x.numel() for x in model.parameters())
 (out/'timeline.json').write_text(json.dumps({'media':md,'windows':windows},indent=2))
 return {'media':md,'windows':windows}
def query_embeddings(model,proc,queries):
 return np.stack([enc(model,proc,'text',text='task: classification | query: '+q)[1][0] for q in queries])
def rank(index,queries,q):
 keys=list(index['windows'][0]['modes']);score={m:np.array([w['modes'][m]['native_embedding'] for w in index['windows']])@q.T for m in keys}
 if 'audio' in keys and 'video' in keys:score['late_mean']=(score['audio']+score['video'])/2
 results=[]
 for i,txt in enumerate(queries):
  x={'query':txt,'score_is_probability':False,'presence':'unknown_without_calibration','modes':{}}
  for m,v in score.items():
   order=np.argsort(-v[:,i],kind='stable')
   x['modes'][m]=[{'window':index['windows'][j]['window'],'score':float(v[j,i])} for j in order]
  results.append(x)
 return results
def load_verified_index(path):
 path=pathlib.Path(path);record=json.load(open(path/'timeline.json'));media=record['media'];source=next(path.glob('original.*'))
 assert digest(source)==media['source_sha256'],'source changed'
 idx=NativeEvidenceIndex(path/'evidence');snap=idx.snapshot(media['source_sha256'])
 assert len(record['windows'])==media['complete_windows']
 for i,w in enumerate(record['windows']):
  lo,hi=w['window'];assert [lo,hi]==[2*i,2*i+2]
  selections=snap.query(media['source_sha256'],lo+1e-6,hi,hi)
  assert len(selections)==2*len(media['modes'])
  for mode,b in w['modes'].items():
   # The row used for search must match the exact native store.
   stored,meta=idx.exact_bundle(b['streams'][0])
   assert meta['source_sha256']==media['source_sha256']
   assert np.array_equal(stored['native_embedding'][0],np.asarray(b['native_embedding'],dtype=stored['native_embedding'].dtype))
 return record
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model-dir',type=pathlib.Path,default=P/'models/gemma2');sub=ap.add_subparsers(dest='command',required=True)
 ig=sub.add_parser('ingest');ig.add_argument('media');ig.add_argument('out');ig.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
 qu=sub.add_parser('query');qu.add_argument('index');qu.add_argument('text',nargs='+')
 args=ap.parse_args();m,proc=load_model(args.model_dir)
 if args.command=='ingest':ingest(args.media,args.out,m,proc,args.modes)
 else:
  idx=load_verified_index(args.index);q=query_embeddings(m,proc,args.text);print(json.dumps(rank(idx,args.text,q),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
