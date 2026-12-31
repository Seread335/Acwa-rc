"""Native audio-only timeline. Direct waveform encoders (no transcript), exact source store."""
import pathlib,sys,argparse,hashlib,resource,math,shutil,time,tempfile,json
import av,numpy as np,torch
from scipy.signal import resample_poly
P=pathlib.Path(__file__).parent
sys.path.insert(0,str(P/'audio'))
from audio_memory import AudioMemory,MODEL_SHA as CSHA,MODEL_REV as CREV
from model_adapter import AutoProcessor,AutoModel,enc,NativeEvidenceIndex,NativeTokenStore,digest
GSHA='197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79';GREV='f9972ac22e696a105c482202646979e33e4b5a1e'
def decode(path):
 frames=[];tm=[];n=0
 with av.open(str(path)) as c:
  for f in c.decode(audio=0):
   assert f.pts is not None and f.sample_rate>0
   a=f.to_ndarray();x=a.T if f.format.is_planar else a.reshape(-1,len(f.layout.channels))
   assert len(x)==f.samples
   if frames:assert x.dtype==frames[0].dtype and x.shape[1]==frames[0].shape[1] and sr==f.sample_rate
   sr=f.sample_rate
   tm.append([n,n+len(x),float(f.pts*f.time_base)]);n+=len(x);frames.append(x.copy())
 if not frames:raise ValueError('No actual audio stream')
 raw=np.concatenate(frames);tl=np.array(tm,dtype=np.float64);origin=tl[0,2]
 assert np.isfinite(raw).all() and len(raw)>=round(.16*sr)
 # Reject discontinuity rather than insert samples.
 if len(tl)>1 and np.max(np.abs(tl[1:,2]-tl[:-1,2]-(tl[:-1,1]-tl[:-1,0])/sr))>1/sr:raise ValueError('Discontinuous audio PTS: split source rather than fabricate samples')
 return raw,tl,sr,float(origin)
def waveform(raw):
 if raw.dtype.kind=='i':return (raw.astype(np.float64)/(2**(8*raw.dtype.itemsize-1))).astype(np.float32)
 if raw.dtype.kind=='u':return (raw.astype(np.float64)-2**(8*raw.dtype.itemsize-1)).astype(np.float32)/(2**(8*raw.dtype.itemsize-1))
 if raw.dtype.kind=='f':return raw.astype(np.float32)
 raise ValueError('Unsupported decoded audio dtype')
def bounds(n,sr,w):
 step=round(w*sr);b=list(range(0,n,step))+[n]
 if len(b)>2 and b[-1]-b[-2]<round(.16*sr):b.pop(-2)
 return [(a,z) for a,z in zip(b[:-1],b[1:])]
def measured(w):
 x=np.asarray(w,dtype=np.float64);rms=np.sqrt(np.mean(x*x,axis=0));peak=np.max(abs(x),axis=0)
 def db(v):return [20*math.log10(float(y)) if y>0 else None for y in v]
 return {'rms_dbfs_per_channel':db(rms),'peak_dbfs_per_channel':db(peak),'rms_linear':rms.tolist(),'peak_linear':peak.tolist(),'note':'Digital amplitude relative to full scale, not acoustic SPL or perceptual loudness.'}
def load_models(names,clap_path,gemma_path):
 models={}
 if 'clap' in names:models['clap']=AudioMemory(clap_path,threads=5)
 if 'gemma' in names:
  assert digest(pathlib.Path(gemma_path)/'model.safetensors')==GSHA
  m=AutoModel.from_pretrained(gemma_path,torch_dtype=torch.float32,local_files_only=True).eval();p=AutoProcessor.from_pretrained(gemma_path,local_files_only=True);models['gemma']=(m,p)
 return models
def queries(models,texts):
 out={}
 for m,model in models.items():
  if m=='clap':
   with torch.inference_mode():out[m]=model.model.encode_text(model.tokenizer(texts),normalize=True).cpu().numpy()
  else:out[m]=np.stack([enc(*model,'text',text='task: classification | query: '+t)[1][0] for t in texts])
 return out
def ingest(src,out,models,granularities=('full','fine','group')):
 src=pathlib.Path(src);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True);t0=time.perf_counter();sh=digest(src);raw,pts,sr,origin=decode(src);w=waveform(raw);n=len(raw)
 # Original byte copy and exact decoder representation. Floating normalization for model only.
 copy=out/('original'+src.suffix.lower());shutil.copyfile(src,copy);assert digest(copy)==sh
 np.savez(out/'source_meta.npz',decoded_pcm=raw,audio_frame_pts=pts,sample_rate=np.array(sr),source_origin_s=np.array(origin))
 idx=NativeEvidenceIndex(out/'evidence');groups={'full':[(0,n)],'fine':bounds(n,sr,.5),'group':bounds(n,sr,2.)};result=[]
 for g in granularities:
  b=groups[g];vec={}
  if 'clap' in models:
   e,pre,inf=models['clap'].embed(w,sr,b);vec['clap']=(e,pre,inf)
  for k,(a,z) in enumerate(b):
   lo,hi=origin+a/sr,origin+z/sr;row={'granularity':g,'sample_range':[a,z],'span_s':[lo,hi],'measured':measured(w[a:z]),'models':{}}
   for m,model in models.items():
    if m=='clap':
     e,pre,inf=vec[m];ar={'native_embedding':e[k:k+1]};st={'prepare_s':pre/len(b),'model_s':inf/len(b)};encid='laion/clap2-xxs-audioxl-s1B@'+CREV
    else:
     q=math.gcd(sr,16000);mono=resample_poly(w[a:z].mean(axis=1),16000//q,sr//q).astype(np.float32)
     ar,e,st=enc(*model,'audio',pcm=mono);ar['encoder_pcm16']=mono;encid='google/embeddinggemma-2@'+GREV
    ar['source_samples']=np.array([a,z],np.int64);meta={'source_sha256':sh,'encoder_id':encid,'source_sample_bounds':[a,z],'span_s':[lo,hi],'granularity':g,'mode':'audio-only','support':'actual contiguous waveform; model intrinsic projection/resampling only'}
    with tempfile.TemporaryDirectory(dir=out) as temp:
     NativeTokenStore(temp).write(ar,meta);keys=[]
     for name in ['native_embedding']+(['last_hidden_state'] if 'last_hidden_state' in ar else []):
      fa=1 if name=='native_embedding' else 2;count=int(np.prod(ar[name].shape[:fa]));keys.append(idx.register(temp,modality='audio-'+m,tensor_key=name,native_dtype=str(ar[name].dtype),spans=np.tile([lo,hi],(count,1)),available_after_s=hi,flatten_axes=fa,time_mapping='source sample time; entire window required',copy=True))
    row['models'][m]={'streams':keys,'stats':st,'native_embedding':ar['native_embedding'][0].tolist()}
   result.append(row)
 meta={'source_sha256':sh,'source_name':src.name,'source_pcm_dtype':str(raw.dtype),'source_samples_per_channel':n,'channels':raw.shape[1],'sample_rate':sr,'source_origin_s':origin,'duration_s':n/sr,'source_pcm_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),'windows':result,'model_parameters':{k:v.parameters if k=='clap' else sum(p.numel() for p in v[0].parameters()) for k,v in models.items()},'wall_s':time.perf_counter()-t0,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
 (out/'timeline.json').write_text(json.dumps(meta,indent=2));return meta
def verify_index(out):
 out=pathlib.Path(out);m=json.load(open(out/'timeline.json'));assert digest(next(out.glob('original.*')))==m['source_sha256'];idx=NativeEvidenceIndex(out/'evidence')
 for w in m['windows']:
  for k,v in w['models'].items():
   b,meta=idx.exact_bundle(v['streams'][0]);assert meta['source_sha256']==m['source_sha256'];assert np.array_equal(np.asarray(v['native_embedding'],dtype=b['native_embedding'].dtype),b['native_embedding'][0]);assert meta['span_s']==w['span_s'] and b['source_samples'].tolist()==w['sample_range']
 return m
def search(record,q,texts):
 results=[]
 for j,txt in enumerate(texts):
  by={}
  for name,v in q.items():
   for g in ['full','fine','group']:
    ws=[w for w in record['windows'] if w['granularity']==g and name in w['models']]
    if not ws:continue
    score=np.array([w['models'][name]['native_embedding'] for w in ws])@v[j]
    order=np.argsort(-score,kind='stable');by[name+'_'+g]=[{'span_s':ws[i]['span_s'],'cosine':float(score[i]),'measured':ws[i]['measured']} for i in order]
  results.append({'query':txt,'event_presence':'unknown','cosine_is_probability':False,'results':by})
 return results
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clap-dir',default=str(P/'audio/models/xxs'));p.add_argument('--gemma-dir',default=str(P/'models/gemma2'));p.add_argument('--encoders',nargs='+',choices=['clap','gemma'],default=['clap']);sub=p.add_subparsers(dest='command',required=True)
 a=sub.add_parser('ingest');a.add_argument('audio');a.add_argument('out');a.add_argument('--granularities',nargs='+',choices=['full','fine','group'],default=['full','fine','group'])
 a=sub.add_parser('query');a.add_argument('index');a.add_argument('text',nargs='+')
 a=p.parse_args();m=load_models(a.encoders,a.clap_dir,a.gemma_dir)
 if a.command=='ingest':print(json.dumps(ingest(a.audio,a.out,m,a.granularities),indent=2))
 else:print(json.dumps(search(verify_index(a.index),queries(m,a.text),a.text),indent=2))
if __name__=='__main__':main()
